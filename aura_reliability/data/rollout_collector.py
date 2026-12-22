"""Real LLM m=5 consensus rollout collector with empirical disagreement (Eq. eq:emp_llm_var).

Computes:
    Var_hat_LLM(q) = (1 / (m*(m-1))) * sum_{a != b} I(Y(y^(a)) != Y(y^(b)))
    Y_consensus(q) = Maj({Y(y^(1)), ..., Y(y^(m))})
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from aura_reliability.data.loaders import AgentQueryRecord
from aura_reliability.utils.io import ensure_dir


def canonicalize_outcome(text: str, benchmark: str) -> str:
    """Map raw model response to a canonical functional equivalence class Y(y)."""
    cleaned = text.strip()
    # Extract first code block / action line if present
    code_match = re.search(r"```(?:sql|bash|sh|python|json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if code_match:
        cleaned = code_match.group(1).strip()
    first_line = cleaned.splitlines()[0].strip() if cleaned else ""
    norm = re.sub(r"\s+", " ", first_line.lower())
    if benchmark == "webarena":
        # Canonicalize browser action tuple: action_type + target
        m = re.search(r"(click|type|goto|scroll|press|select|stop)\s*[\(\[]?([^\]\)\n]{0,60})", norm)
        if m:
            return f"{m.group(1)}:{m.group(2).strip()}"
    elif benchmark == "agentbench":
        # Normalize SQL / shell command whitespace and trailing semicolons
        return norm.rstrip(";")[:120]
    elif benchmark == "swebench_lite":
        # Extract target file/function/command action
        m = re.search(r"([a-z0-9_./\-]+\.py|\bpytest\b[^\n]{0,60}|\bdef\s+[a-z0-9_]+)", norm)
        if m:
            return m.group(1).strip()
    return norm[:100]


def compute_empirical_disagreement(outcomes: Sequence[str]) -> Tuple[float, str]:
    """Compute exact pairwise disagreement Var_hat_LLM(q) (Eq. eq:emp_llm_var) and majority consensus."""
    m = len(outcomes)
    if m < 2:
        return 0.0, outcomes[0] if outcomes else ""
    disagree = 0
    for a in range(m):
        for b in range(m):
            if a != b and outcomes[a] != outcomes[b]:
                disagree += 1
    var_hat = float(disagree / (m * (m - 1)))
    counts = Counter(outcomes)
    consensus = counts.most_common(1)[0][0]
    return var_hat, consensus


def collect_consensus_rollouts(
    records: Sequence[AgentQueryRecord],
    llm_cfg: Dict[str, Any],
    cache_path: Path,
    seed: int = 42,
) -> Dict[str, Dict[str, Any]]:
    """Collect (or resume from checkpoint) m=5 real LLM rollouts for every query record.

    Returns dict mapping query_id -> {
        "outcomes": List[str],
        "consensus": str,
        "emp_var": float,
        "raw_outputs": List[str],
    }
    """
    ensure_dir(cache_path.parent)
    results: Dict[str, Dict[str, Any]] = {}
    if cache_path.exists():
        with open(cache_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rec = json.loads(line)
                    results[rec["query_id"]] = rec

    pending = [r for r in records if r.query_id not in results]
    if not pending:
        return results

    m = int(llm_cfg.get("rollouts_m", 5))
    model_id = llm_cfg.get("model_id", "Qwen/Qwen2.5-7B-Instruct")

    if model_id == "smoke_local":
        rng = np.random.default_rng(seed)
        with open(cache_path, "a", encoding="utf-8") as f:
            for rec in pending:
                unstable = bool(rec.metadata.get("smoke_unstable", False))
                base = rec.reference_action
                outcomes = []
                for k in range(m):
                    if unstable and rng.random() < 0.45:
                        outcomes.append(f"{base}_alt_{k}")
                    else:
                        outcomes.append(base)
                emp_var, consensus = compute_empirical_disagreement(outcomes)
                entry = {
                    "query_id": rec.query_id,
                    "outcomes": outcomes,
                    "consensus": consensus,
                    "emp_var": emp_var,
                    "raw_outputs": outcomes,
                }
                results[rec.query_id] = entry
                f.write(json.dumps(entry) + "\n")
        return results

    # Real HuggingFace LLM inference on Colab GPU
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    load_kwargs: Dict[str, Any] = {"device_map": "auto"}
    if llm_cfg.get("use_4bit", False) and torch.cuda.is_available():
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            bnb_4bit_quant_type="nf4",
        )
    else:
        load_kwargs["dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.eval()

    temperature = float(llm_cfg.get("temperature", 0.2))
    top_p = float(llm_cfg.get("top_p", 0.95))
    max_new_tokens = int(llm_cfg.get("max_new_tokens", 48))
    batch_size = int(llm_cfg.get("rollout_batch_size", 4))

    sys_prompt = (
        "You are an autonomous agent. Output ONLY the single concise next action "
        "(browser action tuple, SQL query, shell command, or target Python file/test command) "
        "on one line with no explanation."
    )

    with open(cache_path, "a", encoding="utf-8") as f:
        for start in range(0, len(pending), batch_size):
            batch_recs = pending[start : start + batch_size]
            prompt_strs = []
            for rec in batch_recs:
                messages = [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": rec.prompt_text[:1024]},
                ]
                if hasattr(tokenizer, "apply_chat_template"):
                    prompt_strs.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                else:
                    prompt_strs.append(f"{sys_prompt}\nUser: {rec.prompt_text[:1024]}\nAssistant:")

            inputs = tokenizer(
                prompt_strs, return_tensors="pt", padding=True, truncation=True, max_length=768
            ).to(model.device)
            prompt_len = inputs["input_ids"].shape[1]

            with torch.no_grad():
                gen = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=temperature,
                    top_p=top_p,
                    num_return_sequences=m,
                    max_new_tokens=max_new_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )

            for b_i, rec in enumerate(batch_recs):
                raw_outputs = [
                    tokenizer.decode(gen[b_i * m + k][prompt_len:], skip_special_tokens=True).strip()
                    for k in range(m)
                ]
                outcomes = [canonicalize_outcome(out, rec.benchmark) for out in raw_outputs]
                emp_var, consensus = compute_empirical_disagreement(outcomes)
                entry = {
                    "query_id": rec.query_id,
                    "outcomes": outcomes,
                    "consensus": consensus,
                    "emp_var": emp_var,
                    "raw_outputs": raw_outputs,
                }
                results[rec.query_id] = entry
                f.write(json.dumps(entry) + "\n")
            f.flush()

    del model, tokenizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results
