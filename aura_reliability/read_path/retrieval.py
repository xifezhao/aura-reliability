"""Dense embedding retrieval (BGE-large-en-v1.5), HNSW top-r lookup, and chronological cache-state replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aura_reliability.data.loaders import AgentQueryRecord
from aura_reliability.data.preprocessing import hard_invariants_match


@dataclass
class ReplayPair:
    query: AgentQueryRecord
    candidate: Optional[AgentQueryRecord]
    cosine_sim: float
    hard_pass: bool
    loss_binary: int  # 1 if Y(y_cache) != Y_consensus(q), else 0
    top_r_candidates: List[Tuple[AgentQueryRecord, float]]


def encode_queries(
    records: Sequence[AgentQueryRecord],
    encoder_name: str = "BAAI/bge-large-en-v1.5",
    batch_size: int = 32,
) -> np.ndarray:
    """Encode prompt_text into L2-normalized dense embeddings."""
    texts = [r.prompt_text for r in records]
    if encoder_name == "tfidf_smoke":
        from sklearn.feature_extraction.text import TfidfVectorizer

        vec = TfidfVectorizer(max_features=256, ngram_range=(1, 2))
        mat = vec.fit_transform(texts).toarray().astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        return mat / norms

    import torch
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(encoder_name)
    model = AutoModel.from_pretrained(encoder_name).to(device)
    model.eval()

    embs: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to(device)
            out = model(**enc)
            # BGE uses [CLS] pooling + L2 normalization
            cls_emb = out.last_hidden_state[:, 0]
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=1)
            embs.append(cls_emb.cpu().numpy().astype(np.float32))
    return np.vstack(embs) if embs else np.zeros((0, 1024), dtype=np.float32)


def chronological_cache_replay(
    records: Sequence[AgentQueryRecord],
    embeddings: np.ndarray,
    rollouts: Dict[str, Dict],
    top_r: int = 5,
    seed_pool_records: Optional[Sequence[AgentQueryRecord]] = None,
    seed_pool_embeddings: Optional[np.ndarray] = None,
    enforce_hard_invariants: bool = True,
) -> List[ReplayPair]:
    """Chronological cache-state replay strictly from preceding sessions (zero future leakage).

    Optionally initializes the cache pool M_0 from disjoint D_train sessions (seed_pool_records).
    For each query q_t in records, retrieves top-r candidates ONLY from entries whose session_id != q_t.session_id
    and that arrived strictly earlier.
    """
    pool_records: List[AgentQueryRecord] = []
    pool_embs: List[np.ndarray] = []

    if seed_pool_records is not None and seed_pool_embeddings is not None:
        for r, e in zip(seed_pool_records, seed_pool_embeddings):
            pool_records.append(r)
            pool_embs.append(e)

    pairs: List[ReplayPair] = []
    for rec, emb in zip(records, embeddings):
        q_cons = rollouts[rec.query_id]["consensus"]
        best_cand: Optional[AgentQueryRecord] = None
        best_sim = -1.0
        top_r_list: List[Tuple[AgentQueryRecord, float]] = []

        if pool_records:
            mat = np.asarray(pool_embs, dtype=np.float32)
            sims = mat @ emb
            # Exclude same-session entries to prevent within-session leakage
            valid_idx = [i for i, pr in enumerate(pool_records) if pr.session_id != rec.session_id]
            if valid_idx:
                v_sims = sims[valid_idx]
                order = np.argsort(-v_sims)[:top_r]
                top_r_list = [(pool_records[valid_idx[o]], float(v_sims[o])) for o in order]
                best_cand, best_sim = top_r_list[0]

        if best_cand is None:
            hard_pass = False
            loss = 1
        else:
            hard_pass = hard_invariants_match(rec, best_cand) if enforce_hard_invariants else True
            cand_cons = rollouts[best_cand.query_id]["consensus"]
            loss = 0 if (q_cons == cand_cons) else 1

        pairs.append(
            ReplayPair(
                query=rec,
                candidate=best_cand,
                cosine_sim=float(max(0.0, best_sim)),
                hard_pass=hard_pass,
                loss_binary=loss,
                top_r_candidates=top_r_list,
            )
        )

        # Populate cache strictly AFTER evaluating q_t
        pool_records.append(rec)
        pool_embs.append(emb)

    return pairs
