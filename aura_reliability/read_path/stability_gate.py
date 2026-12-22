"""Deployable 24-feature CPU Stability Gate g_psi(q) (Section 3.2 & Appendix C).

Aligned with the v6 experimental protocol in main.tex (Tables 7, 8, and 9):
- 18 CPU-computable lexical, slot-structure, dependency-depth, and smoothed unigram PPL features
- 6 zero-cost retrieval-space geometry & cached-neighbor offline variance features (total p = 24)
- Standardized L2-regularized Logistic Regression (C = 1.0) fitted strictly on D_train,
  selecting gamma_gate to maximize precision subject to a >= 92% recall floor.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from aura_reliability.data.loaders import AgentQueryRecord


class ProxyPerplexityScorer:
    """Lightweight CPU smoothed unigram perplexity scorer (zero GPU proxy LM overhead)."""

    def __init__(self, model_id: str = "unigram_cpu"):
        self.model_id = model_id
        self._unigram_counts: Counter = Counter()
        self._total_tokens: int = 0

    def fit_unigram(self, texts: Sequence[str]) -> None:
        self._unigram_counts.clear()
        for t in texts:
            toks = re.findall(r"\w+|[^\w\s]", t.lower())
            self._unigram_counts.update(toks)
        self._total_tokens = sum(self._unigram_counts.values())

    def score_batch(self, texts: Sequence[str]) -> np.ndarray:
        vocab = max(1, len(self._unigram_counts))
        denom = self._total_tokens + vocab
        ppls = []
        for t in texts:
            toks = re.findall(r"\w+|[^\w\s]", t.lower())
            if not toks:
                ppls.append(100.0)
                continue
            nll = -sum(math.log((self._unigram_counts.get(w, 0) + 1.0) / denom) for w in toks) / len(toks)
            ppls.append(float(min(math.exp(nll), 1e4)))
        return np.asarray(ppls, dtype=np.float64)


class StabilityGateFeatureExtractor:
    """Extracts p = 24 strictly CPU-computable features phi_gate(q) matching Appendix C Table 7."""

    FEATURE_NAMES: List[str] = [
        # Group 1: Prompt Entropy (4)
        "token_shannon_entropy",
        "char_to_token_ratio",
        "prompt_token_len",
        "unique_token_ratio",
        # Group 2: Slot Count & Polarity (10)
        "slot_cardinality",
        "numeric_literal_count",
        "date_literal_count",
        "negation_count",
        "has_negation",
        "path_count",
        "flag_count",
        "intent_bucket_0",
        "intent_bucket_1",
        "intent_bucket_2",
        # Group 3: Dependency Depth (3)
        "dep_depth",
        "context_chunks",
        "turn_idx",
        # Group 4: Unigram Perplexity (1)
        "unigram_perplexity",
        # Group 5: Zero-Cost Retrieval Geometry & Cached-Neighbor Offline Stability (6)
        "top1_cosine_sim",
        "top2_cosine_sim",
        "top1_top2_margin",
        "top5_mean_cosine_sim",
        "top1_neighbor_offline_var",
        "top5_mean_neighbor_offline_var",
    ]

    def __init__(self, proxy_model_id: str = "unigram_cpu"):
        self.proxy = ProxyPerplexityScorer(model_id=proxy_model_id)
        self._intent_vocab: Dict[str, int] = {}

    def fit(self, train_records: Sequence[AgentQueryRecord]) -> "StabilityGateFeatureExtractor":
        """Fit top-3 intent vocabulary and smoothed unigram stats strictly on D_train."""
        counts = Counter(r.intent for r in train_records)
        top_intents = [k for k, _ in counts.most_common(3)]
        self._intent_vocab = {k: idx for idx, k in enumerate(top_intents)}
        self.proxy.fit_unigram([r.prompt_text for r in train_records])
        return self

    def transform(
        self,
        records: Sequence[AgentQueryRecord],
        retrieval_stats: Optional[Sequence[Dict[str, float]]] = None,
    ) -> np.ndarray:
        """Extract 24-d feature matrix on CPU.

        If retrieval_stats is provided (one dict per record containing top1_cos, top2_cos,
        top5_mean_cos, top1_neighbor_var, top5_mean_neighbor_var), those 6 zero-cost index
        features are populated directly; otherwise falls back to record.slots metadata or 0.0.
        """
        ppls = self.proxy.score_batch([r.prompt_text for r in records])
        rows: List[List[float]] = []
        for idx, (rec, ppl) in enumerate(zip(records, ppls)):
            text = rec.prompt_text
            toks = re.findall(r"\w+|[^\w\s]", text.lower())
            n_tok = max(1, len(toks))
            freq = Counter(toks)
            entropy = -sum((c / n_tok) * math.log2(c / n_tok) for c in freq.values())
            char_to_tok = len(text) / n_tok
            uniq_ratio = len(freq) / n_tok

            slots = rec.slots
            n_nums = len(slots.get("numbers", []))
            n_dates = len(slots.get("dates", []))
            n_neg = int(slots.get("negation_count", 0))
            has_neg = 1.0 if slots.get("has_negation", False) else 0.0
            n_paths = len(slots.get("paths", []))
            n_flags = len(slots.get("flags", []))
            slot_card = float(n_nums + n_dates + n_paths + n_flags + len([k for k in slots if k.startswith("meta_")]))

            ib = [0.0, 0.0, 0.0]
            if rec.intent in self._intent_vocab:
                ib[self._intent_vocab[rec.intent]] = 1.0

            rstat = retrieval_stats[idx] if retrieval_stats is not None else slots
            top1_cos = float(rstat.get("top1_cos", 0.0))
            top2_cos = float(rstat.get("top2_cos", 0.0))
            margin = top1_cos - top2_cos
            top5_cos = float(rstat.get("top5_mean_cos", top1_cos))
            top1_var = float(rstat.get("top1_neighbor_var", 0.0))
            top5_var = float(rstat.get("top5_mean_neighbor_var", top1_var))

            rows.append(
                [
                    entropy,
                    char_to_tok,
                    float(n_tok),
                    uniq_ratio,
                    slot_card,
                    float(n_nums),
                    float(n_dates),
                    float(n_neg),
                    has_neg,
                    float(n_paths),
                    float(n_flags),
                    ib[0],
                    ib[1],
                    ib[2],
                    float(rec.dep_depth),
                    float(rec.context_chunks),
                    float(rec.turn_idx),
                    float(ppl),
                    top1_cos,
                    top2_cos,
                    margin,
                    top5_cos,
                    top1_var,
                    top5_var,
                ]
            )
        arr = np.asarray(rows, dtype=np.float64)
        assert arr.shape[1] == 24, f"Expected 24 features, got {arr.shape[1]}"
        return arr


class DeployableStabilityGate:
    """Standardized L2-regularized Logistic Regression stability gate g_psi(q) (C = 1.0, CPU)."""

    def __init__(
        self,
        C: float = 1.0,
        cv_folds: int = 5,
        min_recall: float = 0.92,
        proxy_model_id: str = "unigram_cpu",
        seed: int = 42,
        **legacy_kwargs: object,
    ):
        # Accept and ignore legacy tree kwargs for backwards compatibility with older callers.
        _ = legacy_kwargs
        self.C = float(C)
        self.cv_folds = int(cv_folds)
        self.min_recall = float(min_recall)
        self.seed = int(seed)
        self.extractor = StabilityGateFeatureExtractor(proxy_model_id=proxy_model_id)
        self.model: Optional[Pipeline] = None
        self.gamma_gate: float = 0.5
        self._constant_pred: Optional[float] = None

    def _make_clf(self) -> Pipeline:
        return Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=self.C,
                        penalty="l2",
                        solver="lbfgs",
                        max_iter=1000,
                        random_state=self.seed,
                    ),
                ),
            ]
        )

    def fit(
        self,
        train_records: Sequence[AgentQueryRecord],
        train_emp_vars: Sequence[float],
        tau_noise: float = 0.01,
        train_retrieval_stats: Optional[Sequence[Dict[str, float]]] = None,
        train_neighbor_vars: Optional[Sequence[float]] = None,
    ) -> "DeployableStabilityGate":
        """Train L2 logistic gate on D_train and pick gamma_gate maximizing precision s.t. recall >= 0.92."""
        self.extractor.fit(train_records)
        X = self.extractor.transform(train_records, retrieval_stats=train_retrieval_stats)
        q_vars = np.asarray(train_emp_vars, dtype=np.float64)
        if train_neighbor_vars is not None:
            nb_vars = np.asarray(train_neighbor_vars, dtype=np.float64)
            z = ((q_vars <= tau_noise) & (nb_vars <= tau_noise)).astype(np.int64)
        else:
            z = (q_vars <= tau_noise).astype(np.int64)

        if len(set(z.tolist())) < 2:
            self._constant_pred = float(z[0])
            self.gamma_gate = 0.5
            return self

        min_class = int(min(np.sum(z == 0), np.sum(z == 1)))
        n_splits = min(self.cv_folds, min_class)
        if n_splits >= 2:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)
            oof_probs = np.zeros(len(z), dtype=np.float64)
            for tr_i, va_i in skf.split(X, z):
                clf_cv = self._make_clf()
                clf_cv.fit(X[tr_i], z[tr_i])
                oof_probs[va_i] = clf_cv.predict_proba(X[va_i])[:, 1]
        else:
            clf_tmp = self._make_clf()
            clf_tmp.fit(X, z)
            oof_probs = clf_tmp.predict_proba(X)[:, 1]

        best_gamma = 0.5
        best_prec = -1.0
        for g in np.linspace(0.05, 0.95, 91):
            preds = (oof_probs >= g).astype(np.int64)
            rec = recall_score(z, preds, zero_division=0)
            if rec >= self.min_recall:
                prec = precision_score(z, preds, zero_division=0)
                if prec > best_prec:
                    best_prec = prec
                    best_gamma = float(g)
        self.gamma_gate = best_gamma

        self.model = self._make_clf()
        self.model.fit(X, z)
        return self

    def predict_proba(
        self,
        records: Sequence[AgentQueryRecord],
        retrieval_stats: Optional[Sequence[Dict[str, float]]] = None,
    ) -> np.ndarray:
        X = self.extractor.transform(records, retrieval_stats=retrieval_stats)
        if self._constant_pred is not None or self.model is None:
            val = self._constant_pred if self._constant_pred is not None else 1.0
            return np.full(len(records), val, dtype=np.float64)
        return self.model.predict_proba(X)[:, 1]

    def predict(
        self,
        records: Sequence[AgentQueryRecord],
        retrieval_stats: Optional[Sequence[Dict[str, float]]] = None,
    ) -> np.ndarray:
        probs = self.predict_proba(records, retrieval_stats=retrieval_stats)
        return probs >= self.gamma_gate

    def evaluate_diagnostics(
        self,
        test_records: Sequence[AgentQueryRecord],
        test_emp_vars: Sequence[float],
        tau_noise: float = 0.01,
        test_retrieval_stats: Optional[Sequence[Dict[str, float]]] = None,
        test_neighbor_vars: Optional[Sequence[float]] = None,
    ) -> Dict[str, float]:
        """Measure held-out AUROC, precision, recall, admission rate, and single-core CPU latency (ms)."""
        X = self.extractor.transform(test_records, retrieval_stats=test_retrieval_stats)
        q_vars = np.asarray(test_emp_vars, dtype=np.float64)
        if test_neighbor_vars is not None:
            nb_vars = np.asarray(test_neighbor_vars, dtype=np.float64)
            z_true = ((q_vars <= tau_noise) & (nb_vars <= tau_noise)).astype(np.int64)
        else:
            z_true = (q_vars <= tau_noise).astype(np.int64)

        latencies_ms = []
        for i in range(min(len(X), 200)):
            x_row = X[i : i + 1]
            t0 = time.perf_counter()
            if self.model is not None:
                _ = self.model.predict_proba(x_row)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if self._constant_pred is not None or self.model is None:
            probs = np.full(len(X), self._constant_pred if self._constant_pred is not None else 1.0)
        else:
            probs = self.model.predict_proba(X)[:, 1]
        preds = (probs >= self.gamma_gate).astype(np.int64)

        auroc = float(roc_auc_score(z_true, probs)) if len(set(z_true.tolist())) == 2 else float("nan")
        return {
            "auroc": auroc,
            "precision": float(precision_score(z_true, preds, zero_division=0)),
            "recall": float(recall_score(z_true, preds, zero_division=0)),
            "admission_rate": float(np.mean(preds)),
            "gamma_gate": float(self.gamma_gate),
            "median_cpu_latency_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
        }
