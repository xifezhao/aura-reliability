"""Unit tests enforcing Zero Data Leakage across session splits and chronological cache replay."""

from __future__ import annotations

import numpy as np

from aura_reliability.data.loaders import _build_smoke_fixture
from aura_reliability.data.preprocessing import resplit_cal_test_by_session, session_level_split
from aura_reliability.read_path.retrieval import chronological_cache_replay, encode_queries
from aura_reliability.utils.audit import AuditLedger


def test_session_level_split_zero_overlap():
    records = _build_smoke_fixture("webarena", 90)
    d_train, d_cal, d_test = session_level_split(records, 0.30, 0.30, 0.40, seed=42)
    s_tr = {r.session_id for r in d_train}
    s_cal = {r.session_id for r in d_cal}
    s_te = {r.session_id for r in d_test}
    assert s_tr.isdisjoint(s_cal)
    assert s_tr.isdisjoint(s_te)
    assert s_cal.isdisjoint(s_te)
    assert len(d_train) + len(d_cal) + len(d_test) == len(records)


def test_resplit_cal_test_zero_session_overlap():
    records = _build_smoke_fixture("agentbench", 60)
    cal_i, test_i = resplit_cal_test_by_session(records, cal_fraction=3.0 / 7.0, seed=7)
    s_cal = {records[i].session_id for i in cal_i}
    s_te = {records[i].session_id for i in test_i}
    assert s_cal.isdisjoint(s_te)
    assert len(cal_i) + len(test_i) == len(records)


def test_chronological_replay_no_future_or_self_leakage():
    records = _build_smoke_fixture("swebench_lite", 30)
    embs = encode_queries(records, encoder_name="tfidf_smoke")
    rollouts = {r.query_id: {"consensus": r.reference_action, "emp_var": 0.0} for r in records}
    pairs = chronological_cache_replay(records, embs, rollouts, top_r=5)
    # First query with empty seed pool must have candidate=None
    assert pairs[0].candidate is None
    seen_ids = set()
    for p in pairs:
        if p.candidate is not None:
            assert p.candidate.query_id in seen_ids, "Future query leaked into cache!"
            assert p.candidate.session_id != p.query.session_id, "Same-session query leaked into cache!"
        seen_ids.add(p.query.query_id)


def test_audit_ledger_tamper_detection():
    ledger = AuditLedger()
    ledger.append("CALIBRATE", {"lambda_sel": 0.14, "eps": 0.02})
    ledger.append("PROMOTE", {"skill_id": "s_01", "e_value": 24.5})
    assert ledger.verify_integrity()
    # Tamper payload -> integrity must fail
    ledger.records[0]["payload"]["lambda_sel"] = 0.99
    assert not ledger.verify_integrity()
