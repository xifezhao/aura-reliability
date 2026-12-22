"""Cryptographic hash-chained audit logging (Section 6, Eq. audit_chain)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class AuditLedger:
    """Append-only SHA-256 hash chain: h_k = SHA256(h_{k-1} || payload_k)."""

    genesis_hash: str = "0" * 64
    records: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def tip_hash(self) -> str:
        return self.records[-1]["hash"] if self.records else self.genesis_hash

    def append(self, event_type: str, payload: Dict[str, Any]) -> str:
        prev = self.tip_hash
        canonical = json.dumps({"event": event_type, "payload": payload}, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256((prev + canonical).encode("utf-8")).hexdigest()
        self.records.append(
            {
                "index": len(self.records),
                "prev_hash": prev,
                "event": event_type,
                "payload": payload,
                "hash": digest,
            }
        )
        return digest

    def verify_integrity(self) -> bool:
        prev = self.genesis_hash
        for rec in self.records:
            if rec["prev_hash"] != prev:
                return False
            canonical = json.dumps(
                {"event": rec["event"], "payload": rec["payload"]}, sort_keys=True, separators=(",", ":")
            )
            expected = hashlib.sha256((prev + canonical).encode("utf-8")).hexdigest()
            if rec["hash"] != expected:
                return False
            prev = expected
        return True
