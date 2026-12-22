"""Session-level zero-leakage dataset splitting and hard invariant verification."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from aura_reliability.data.loaders import AgentQueryRecord


def session_level_split(
    records: Sequence[AgentQueryRecord],
    train_ratio: float = 0.30,
    cal_ratio: float = 0.30,
    test_ratio: float = 0.40,
    seed: int = 42,
) -> Tuple[List[AgentQueryRecord], List[AgentQueryRecord], List[AgentQueryRecord]]:
    """Partition records strictly at the session level into disjoint D_train, D_cal, D_test."""
    if abs((train_ratio + cal_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    sessions = sorted({r.session_id for r in records})
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sessions))
    shuffled_sessions = [sessions[i] for i in perm]

    n_sess = len(shuffled_sessions)
    n_train = max(1, int(round(n_sess * train_ratio)))
    n_cal = max(1, int(round(n_sess * cal_ratio)))
    if n_train + n_cal >= n_sess:
        n_cal = max(1, (n_sess - n_train) // 2)

    train_set = set(shuffled_sessions[:n_train])
    cal_set = set(shuffled_sessions[n_train : n_train + n_cal])
    test_set = set(shuffled_sessions[n_train + n_cal :])

    assert train_set.isdisjoint(cal_set), "Data leakage between D_train and D_cal!"
    assert train_set.isdisjoint(test_set), "Data leakage between D_train and D_test!"
    assert cal_set.isdisjoint(test_set), "Data leakage between D_cal and D_test!"

    d_train = [r for r in records if r.session_id in train_set]
    d_cal = [r for r in records if r.session_id in cal_set]
    d_test = [r for r in records if r.session_id in test_set]
    return d_train, d_cal, d_test


def resplit_cal_test_by_session(
    cal_test_records: Sequence[AgentQueryRecord],
    cal_fraction: float,
    seed: int,
) -> Tuple[List[int], List[int]]:
    """Return disjoint (cal_indices, test_indices) grouped strictly by session_id."""
    sess_to_indices: Dict[str, List[int]] = {}
    for idx, rec in enumerate(cal_test_records):
        sess_to_indices.setdefault(rec.session_id, []).append(idx)

    sessions = sorted(sess_to_indices.keys())
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(sessions))
    n_cal = max(1, int(round(len(sessions) * cal_fraction)))
    n_cal = min(n_cal, len(sessions) - 1)

    cal_idx: List[int] = []
    test_idx: List[int] = []
    for pos, s_i in enumerate(perm):
        s_id = sessions[s_i]
        if pos < n_cal:
            cal_idx.extend(sess_to_indices[s_id])
        else:
            test_idx.extend(sess_to_indices[s_id])
    return cal_idx, test_idx


def hard_invariants_match(q: AgentQueryRecord, cached: AgentQueryRecord) -> bool:
    """Check strict hard invariant equivalence: ACL, ENV, negation polarity, numeric/date/flag slots."""
    if q.acl_domain != cached.acl_domain:
        return False
    if q.env_version != cached.env_version:
        return False
    if q.slots.get("has_negation") != cached.slots.get("has_negation"):
        return False
    if q.slots.get("numbers") != cached.slots.get("numbers"):
        return False
    if q.slots.get("dates") != cached.slots.get("dates"):
        return False
    if q.slots.get("flags") != cached.slots.get("flags"):
        return False
    return True
