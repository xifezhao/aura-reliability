"""Non-substitutability cross-encoder scorer s_theta(q, q_tilde) in [0, 1].

Strictly trained on D_train pairs only; frozen prior to D_cal and D_test scoring.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from aura_reliability.read_path.retrieval import ReplayPair


class NonSubstitutabilityScorer:
    """Fine-tuned DeBERTa-v3-small cross-encoder (or logistic smoke scorer for smoke.yaml)."""

    def __init__(
        self,
        model_id: str = "microsoft/deberta-v3-small",
        epochs: int = 3,
        batch_size: int = 16,
        learning_rate: float = 3e-5,
        max_length: int = 256,
        seed: int = 42,
    ):
        self.model_id = model_id
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.max_length = max_length
        self.seed = seed
        self._model = None
        self._tokenizer = None
        self._smoke_clf = None

    @staticmethod
    def _pair_features_smoke(pairs: Sequence[ReplayPair]) -> np.ndarray:
        feats = []
        for p in pairs:
            cos = p.cosine_sim
            hp = 1.0 if p.hard_pass else 0.0
            same_intent = 1.0 if (p.candidate is not None and p.query.intent == p.candidate.intent) else 0.0
            len_diff = (
                abs(len(p.query.prompt_text) - len(p.candidate.prompt_text)) / 500.0
                if p.candidate is not None
                else 1.0
            )
            feats.append([1.0 - cos, 1.0 - hp, 1.0 - same_intent, len_diff])
        return np.asarray(feats, dtype=np.float64)

    def fit(self, train_pairs: Sequence[ReplayPair]) -> "NonSubstitutabilityScorer":
        """Train cross-encoder strictly on D_train pairs to predict P(L_i = 1 | q, q_tilde)."""
        valid_pairs = [p for p in train_pairs if p.candidate is not None]
        if not valid_pairs:
            return self

        y = np.asarray([p.loss_binary for p in valid_pairs], dtype=np.int64)
        if self.model_id == "logreg_smoke" or len(set(y.tolist())) < 2:
            from sklearn.linear_model import LogisticRegression

            X = self._pair_features_smoke(valid_pairs)
            if len(set(y.tolist())) < 2:
                self._smoke_clf = ("constant", float(y[0]))
            else:
                clf = LogisticRegression(random_state=self.seed, C=1.0, max_iter=500)
                clf.fit(X, y)
                self._smoke_clf = ("logreg", clf)
            return self

        import torch
        from torch.utils.data import DataLoader, Dataset
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        torch.manual_seed(self.seed)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_id, num_labels=2).to(device)

        texts_a = [p.query.prompt_text[:512] for p in valid_pairs]
        texts_b = [p.candidate.prompt_text[:512] for p in valid_pairs]

        class PairDS(Dataset):
            def __len__(self):
                return len(texts_a)

            def __getitem__(self, idx):
                return texts_a[idx], texts_b[idx], int(y[idx])

        def collate(batch):
            a, b, labels = zip(*batch)
            enc = self._tokenizer(
                list(a),
                list(b),
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc["labels"] = torch.tensor(labels, dtype=torch.long)
            return enc

        loader = DataLoader(PairDS(), batch_size=self.batch_size, shuffle=True, collate_fn=collate)
        opt = torch.optim.AdamW(self._model.parameters(), lr=self.learning_rate, weight_decay=0.01)

        self._model.train()
        for _ in range(self.epochs):
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                opt.zero_grad()
                out = self._model(**batch)
                out.loss.backward()
                opt.step()
        self._model.eval()
        return self

    def score_pairs(self, pairs: Sequence[ReplayPair]) -> np.ndarray:
        """Return non-substitutability scores s_theta(q, q_tilde) in [0, 1] (higher = riskier)."""
        scores = np.ones(len(pairs), dtype=np.float64)
        valid_idx = [i for i, p in enumerate(pairs) if p.candidate is not None]
        if not valid_idx:
            return scores

        valid_pairs = [pairs[i] for i in valid_idx]
        if self._smoke_clf is not None:
            kind, obj = self._smoke_clf
            if kind == "constant":
                preds = np.full(len(valid_pairs), obj, dtype=np.float64)
            else:
                X = self._pair_features_smoke(valid_pairs)
                preds = obj.predict_proba(X)[:, 1]
            for idx, val in zip(valid_idx, preds):
                scores[idx] = float(np.clip(val, 0.0, 1.0))
            return scores

        import torch

        device = next(self._model.parameters()).device
        self._model.eval()
        preds_list: List[float] = []
        with torch.no_grad():
            for i in range(0, len(valid_pairs), self.batch_size):
                chunk = valid_pairs[i : i + self.batch_size]
                enc = self._tokenizer(
                    [p.query.prompt_text[:512] for p in chunk],
                    [p.candidate.prompt_text[:512] for p in chunk],
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to(device)
                logits = self._model(**enc).logits
                probs = torch.softmax(logits, dim=-1)[:, 1].cpu().numpy()
                preds_list.extend(probs.tolist())

        for idx, val in zip(valid_idx, preds_list):
            scores[idx] = float(np.clip(val, 0.0, 1.0))
        return scores
