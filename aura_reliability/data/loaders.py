"""Loaders for real public benchmarks: WebArena, AgentBench (DB/OS), and SWE-bench Lite.

No fake benchmark results are ever produced. The `smoke_fixture` source is used
exclusively by `configs/smoke.yaml` for offline local pipeline & unit verification.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List

import requests


@dataclass
class AgentQueryRecord:
    query_id: str
    session_id: str
    benchmark: str
    turn_idx: int
    prompt_text: str
    intent: str
    slots: Dict[str, Any]
    acl_domain: str
    env_version: str
    dep_depth: int
    context_chunks: int
    reference_action: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


def _extract_slots(text: str, extra_slots: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Extract deterministic structural slots (numbers, dates, paths, negations, SQL/CLI tokens)."""
    numbers = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)
    negations = re.findall(r"\b(?:not|no|never|without|exclude|except|don't|doesn't|isn't|aren't|!=|<>)\b", text.lower())
    paths = re.findall(r"(?:/[\w.\-]+)+|[\w\-]+\.(?:py|sql|json|csv|sh|txt|md)", text)
    flags = re.findall(r"(?:^|\s)(--?[a-zA-Z0-9][\w\-]*)", text)
    slots: Dict[str, Any] = {
        "numbers": sorted(set(numbers)),
        "dates": sorted(set(dates)),
        "negation_count": len(negations),
        "has_negation": len(negations) > 0,
        "paths": sorted(set(paths)),
        "flags": sorted(set(flags)),
    }
    if extra_slots:
        for k, v in extra_slots.items():
            if v is not None:
                slots[f"meta_{k}"] = str(v)
    return slots


def load_webarena(cfg: Dict[str, Any], cache_dir: Path) -> List[AgentQueryRecord]:
    """Load real 812 WebArena tasks from web-arena-x/webarena config_files/test.raw.json."""
    if cfg.get("source") == "smoke_fixture":
        return _build_smoke_fixture("webarena", int(cfg.get("max_tasks", 80)))

    cache_file = cache_dir / "webarena_test_raw.json"
    if not cache_file.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        resp = requests.get(cfg["url"], timeout=60)
        resp.raise_for_status()
        cache_file.write_text(resp.text, encoding="utf-8")

    raw_tasks = json.loads(cache_file.read_text(encoding="utf-8"))
    max_tasks = int(cfg.get("max_tasks", len(raw_tasks)))
    records: List[AgentQueryRecord] = []
    for item in raw_tasks[:max_tasks]:
        tid = str(item.get("task_id", len(records)))
        sites = item.get("sites", ["web"])
        site_key = "+".join(sorted(sites)) if isinstance(sites, list) else str(sites)
        intent_text = str(item.get("intent", "")).strip()
        template = str(item.get("intent_template", "navigate")).strip()
        inst_dict = item.get("instantiation_dict") or {}
        start_url = str(item.get("start_url", ""))
        prompt = f"[Site: {site_key}] [URL: {start_url}] Goal: {intent_text}"

        # Canonical intent category from template prefix
        intent_cat = re.sub(r"\{\{.*?\}\}", "<SLOT>", template)[:48]
        slots = _extract_slots(intent_text, extra_slots={"site": site_key, **inst_dict})
        eval_ref = json.dumps(item.get("eval", {}), sort_keys=True)
        records.append(
            AgentQueryRecord(
                query_id=f"webarena_{tid}",
                session_id=f"wa_sess_{tid}",
                benchmark="webarena",
                turn_idx=1 + (int(tid) % 6 if tid.isdigit() else 0),
                prompt_text=prompt,
                intent=intent_cat,
                slots=slots,
                acl_domain=site_key,
                env_version="webarena_v1",
                dep_depth=1 + len(sites) if isinstance(sites, list) else 1,
                context_chunks=max(1, len(start_url.split("/")) - 2),
                reference_action=eval_ref,
                metadata={"task_id": tid, "sites": sites},
            )
        )
    return records


def load_agentbench_db_os(cfg: Dict[str, Any], cache_dir: Path) -> List[AgentQueryRecord]:
    """Load real AgentBench DB & OS trajectories from HuggingFace zai-org/AgentInstruct."""
    if cfg.get("source") == "smoke_fixture":
        return _build_smoke_fixture("agentbench", int(cfg.get("max_tasks", 80)))

    from datasets import load_dataset

    dataset_id = cfg.get("dataset_id", "zai-org/AgentInstruct")
    splits = cfg.get("splits", ["db", "os"])
    max_tasks = int(cfg.get("max_tasks", 1200))
    records: List[AgentQueryRecord] = []

    per_split_cap = max(1, max_tasks // len(splits))
    for sp in splits:
        ds = load_dataset(dataset_id, split=sp, cache_dir=str(cache_dir))
        count = 0
        for row_idx, row in enumerate(ds):
            if count >= per_split_cap:
                break
            convs = row.get("conversations", [])
            session_id = f"ab_{sp}_{row.get('id', row_idx)}"
            # Extract actual task turn: for 'os' split, conversations[0..5] is a 1-shot demo and conversations[6] holds the real task
            if sp == "os" and len(convs) > 6:
                raw_os = str(convs[6].get("value", "")).strip()
                cleaned_os = re.sub(r".*?My problem is:\s*", "", raw_os, flags=re.IGNORECASE | re.DOTALL)
                u_text = re.sub(r"\s+", " ", cleaned_os).strip()
                a_text = str(convs[7].get("value", "") if len(convs) > 7 else convs[1].get("value", "")).strip()
                prompt = f"[Track: OS] {u_text[:1200]}"
                slots = _extract_slots(u_text[:1200], extra_slots={"track": sp})
                records.append(
                    AgentQueryRecord(
                        query_id=f"{session_id}_t1",
                        session_id=session_id,
                        benchmark="agentbench",
                        turn_idx=1,
                        prompt_text=prompt,
                        intent=f"agentbench_{sp}",
                        slots=slots,
                        acl_domain=f"track_{sp}",
                        env_version=f"agentbench_{sp}_v1",
                        dep_depth=min(6, 1 + len(convs) // 2),
                        context_chunks=max(1, len(u_text) // 256),
                        reference_action=a_text[:512],
                        metadata={"track": sp, "num_turns": len(convs) // 2},
                    )
                )
                count += 1
                continue

            # Extract user-assistant turns after initial system/instruction turn
            turn_num = 0
            for i in range(0, len(convs) - 1, 2):
                u_msg = convs[i]
                a_msg = convs[i + 1]
                u_text = str(u_msg.get("value", "")).strip()
                a_text = str(a_msg.get("value", "")).strip()
                if not u_text or not a_text:
                    continue
                turn_num += 1
                # Keep one representative turn per session to strictly uphold session independence
                if turn_num == 1:
                    prompt = f"[Track: {sp.upper()}] {u_text[:1200]}"
                    slots = _extract_slots(u_text[:1200], extra_slots={"track": sp})
                    records.append(
                        AgentQueryRecord(
                            query_id=f"{session_id}_t{turn_num}",
                            session_id=session_id,
                            benchmark="agentbench",
                            turn_idx=turn_num,
                            prompt_text=prompt,
                            intent=f"agentbench_{sp}",
                            slots=slots,
                            acl_domain=f"track_{sp}",
                            env_version=f"agentbench_{sp}_v1",
                            dep_depth=min(6, 1 + len(convs) // 2),
                            context_chunks=max(1, len(u_text) // 256),
                            reference_action=a_text[:512],
                            metadata={"track": sp, "num_turns": len(convs) // 2},
                        )
                    )
                    count += 1
                    break
    return records


def load_swebench_lite(cfg: Dict[str, Any], cache_dir: Path) -> List[AgentQueryRecord]:
    """Load real 300 SWE-bench Lite issues from HuggingFace princeton-nlp/SWE-bench_Lite."""
    if cfg.get("source") == "smoke_fixture":
        return _build_smoke_fixture("swebench_lite", int(cfg.get("max_tasks", 80)))

    from datasets import load_dataset

    dataset_id = cfg.get("dataset_id", "princeton-nlp/SWE-bench_Lite")
    split = cfg.get("split", "test")
    max_tasks = int(cfg.get("max_tasks", 300))
    ds = load_dataset(dataset_id, split=split, cache_dir=str(cache_dir))

    records: List[AgentQueryRecord] = []
    for row in ds:
        if len(records) >= max_tasks:
            break
        iid = str(row["instance_id"])
        repo = str(row["repo"])
        base_commit = str(row.get("base_commit", ""))[:8]
        version = str(row.get("version", "unknown"))
        prob = str(row.get("problem_statement", "")).strip()
        patch = str(row.get("patch", "")).strip()
        prompt = f"[Repo: {repo}@{version}] Issue: {prob[:1200]}"
        slots = _extract_slots(prob[:1200], extra_slots={"repo": repo, "version": version})
        records.append(
            AgentQueryRecord(
                query_id=f"swe_{iid}",
                session_id=f"swe_sess_{iid}",
                benchmark="swebench_lite",
                turn_idx=1,
                prompt_text=prompt,
                intent=f"swe_fix_{repo.split('/')[-1]}",
                slots=slots,
                acl_domain=repo,
                env_version=f"{repo}@{version}",
                dep_depth=min(8, 1 + prob.count("Traceback") + prob.count(".py")),
                context_chunks=max(1, len(prob) // 300),
                reference_action=patch[:512],
                metadata={"repo": repo, "base_commit": base_commit, "version": version},
            )
        )
    return records


def load_benchmark(name: str, cfg: Dict[str, Any], cache_dir: Path) -> List[AgentQueryRecord]:
    if name == "webarena":
        return load_webarena(cfg, cache_dir)
    if name == "agentbench":
        return load_agentbench_db_os(cfg, cache_dir)
    if name == "swebench_lite":
        return load_swebench_lite(cfg, cache_dir)
    raise ValueError(f"Unknown benchmark: {name}")


def _build_smoke_fixture(benchmark: str, n_tasks: int) -> List[AgentQueryRecord]:
    """Deterministic offline fixture strictly for local smoke testing (`configs/smoke.yaml`)."""
    templates = [
        ("search_order", "Find order number {num} from date 2024-0{m}-15 in module {mod}"),
        ("filter_item", "List items where price <= {num} and do not include archived in {mod}"),
        ("update_status", "Update ticket {num} status to resolved in {mod}/handler.py --force"),
        ("diagnose_err", "Inspect Traceback in {mod}/core.py line {num} for regression"),
    ]
    mods = ["shop", "gitlab", "sql_db", "os_shell"]
    records: List[AgentQueryRecord] = []
    for i in range(n_tasks):
        intent, tmpl = templates[i % len(templates)]
        mod = mods[(i // 4) % len(mods)]
        # Create structured near-duplicates + slot-mutated pairs to exercise retrieval and hard filters
        num = 100 + (i % 6)
        m = 1 + (i % 3)
        text = tmpl.format(num=num, m=m, mod=mod)
        if i % 5 == 0:
            text += " Explain all possible edge cases and ambiguous interpretations in detail."
        slots = _extract_slots(text, extra_slots={"mod": mod})
        records.append(
            AgentQueryRecord(
                query_id=f"{benchmark}_smoke_{i}",
                session_id=f"{benchmark}_sess_{i}",
                benchmark=benchmark,
                turn_idx=1 + (i % 5),
                prompt_text=text,
                intent=intent,
                slots=slots,
                acl_domain=mod,
                env_version=f"{benchmark}_v1",
                dep_depth=1 + (i % 4),
                context_chunks=1 + (i % 3),
                reference_action=f"ACTION({intent}, {mod}, {num})",
                metadata={"smoke_unstable": (i % 5 == 0)},
            )
        )
    return records
