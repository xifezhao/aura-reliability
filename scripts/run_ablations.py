"""Ablation Studies: Table 2 (Stability Gating & Hard Invariants) and Table 3 (Betting Schedules)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from aura_reliability.data.loaders import load_benchmark
from aura_reliability.data.preprocessing import resplit_cal_test_by_session, session_level_split
from aura_reliability.data.rollout_collector import collect_consensus_rollouts
from aura_reliability.read_path.cross_encoder import NonSubstitutabilityScorer
from aura_reliability.read_path.retrieval import chronological_cache_replay, encode_queries
from aura_reliability.read_path.selective_ltt import (
    build_candidate_grid_from_train,
    evaluate_selective_risk,
    fixed_sequence_testing_ltt,
)
from aura_reliability.read_path.stability_gate import DeployableStabilityGate
from aura_reliability.utils.io import ensure_dir, load_config, save_csv, save_json, summarize_array
from aura_reliability.utils.seed import set_global_seed
from aura_reliability.write_path.betting_martingale import run_betting_stream


def run_gating_ablation(cfg: Dict[str, Any], out_dir: Path, cache_dir: Path) -> Dict[str, Any]:
    """Table 2: WebArena ablation of stability gate g_psi and hard invariant slot filtering."""
    seed = int(cfg["seed"])
    set_global_seed(seed)
    eps = 0.02
    delta = float(cfg["selective_ltt"]["delta_risk"])

    records = load_benchmark("webarena", cfg["benchmarks"]["webarena"], cache_dir)
    max_q = int(cfg["llm"].get("max_rollout_queries_per_benchmark", len(records)))
    records = records[:max_q]

    rollouts = collect_consensus_rollouts(records, cfg["llm"], cache_dir / "rollouts_webarena.jsonl", seed=seed)
    embs = encode_queries(records, encoder_name=cfg["retrieval"]["dense_encoder"])
    id_to_emb = {r.query_id: e for r, e in zip(records, embs)}

    sp_cfg = cfg["splits"]
    d_train, d_cal_init, d_test_init = session_level_split(
        records, float(sp_cfg["train_ratio"]), float(sp_cfg["cal_ratio"]), float(sp_cfg["test_ratio"]), seed=seed
    )
    train_embs = np.asarray([id_to_emb[r.query_id] for r in d_train], dtype=np.float32)
    cal_test_records = d_cal_init + d_test_init
    ct_embs = np.asarray([id_to_emb[r.query_id] for r in cal_test_records], dtype=np.float32)

    top_r = int(cfg["retrieval"]["top_r"])
    train_pairs = chronological_cache_replay(d_train, train_embs, rollouts, top_r=top_r, enforce_hard_invariants=True)
    ct_pairs_hard = chronological_cache_replay(
        cal_test_records, ct_embs, rollouts, top_r=top_r,
        seed_pool_records=d_train, seed_pool_embeddings=train_embs, enforce_hard_invariants=True,
    )
    ct_pairs_nohard = chronological_cache_replay(
        cal_test_records, ct_embs, rollouts, top_r=top_r,
        seed_pool_records=d_train, seed_pool_embeddings=train_embs, enforce_hard_invariants=False,
    )

    ce_cfg = cfg["cross_encoder"]
    scorer = NonSubstitutabilityScorer(
        model_id=ce_cfg["model_id"],
        epochs=int(ce_cfg["epochs"]),
        batch_size=int(ce_cfg["batch_size"]),
        learning_rate=float(ce_cfg["learning_rate"]),
        max_length=int(ce_cfg["max_length"]),
        seed=seed,
    ).fit(train_pairs)

    train_scores = scorer.score_pairs(train_pairs)
    train_hard = np.asarray([p.hard_pass for p in train_pairs], dtype=bool)
    grid = build_candidate_grid_from_train(train_scores, train_hard, grid_size=int(cfg["selective_ltt"]["grid_size_M"]))

    ct_scores = scorer.score_pairs(ct_pairs_hard)
    ct_losses = np.asarray([p.loss_binary for p in ct_pairs_hard], dtype=np.int64)
    ct_hard = np.asarray([p.hard_pass for p in ct_pairs_hard], dtype=bool)
    ct_nohard = np.asarray([p.hard_pass for p in ct_pairs_nohard], dtype=bool)

    sg_cfg = cfg["stability_gate"]
    tau_noise = float(sg_cfg["noise_threshold_multiplier"]) * eps
    train_emp_vars = np.asarray([rollouts[r.query_id]["emp_var"] for r in d_train], dtype=np.float64)
    ct_emp_vars = np.asarray([rollouts[r.query_id]["emp_var"] for r in cal_test_records], dtype=np.float64)
    gate = DeployableStabilityGate(
        n_estimators=int(sg_cfg["n_estimators"]),
        max_depth=int(sg_cfg["max_depth"]),
        learning_rate=float(sg_cfg["learning_rate"]),
        min_child_samples=int(sg_cfg["min_child_samples"]),
        reg_lambda=float(sg_cfg["reg_lambda"]),
        cv_folds=int(sg_cfg["cv_folds"]),
        min_recall=float(sg_cfg["min_recall"]),
        proxy_model_id=cfg["llm"].get("proxy_ppl_model_id", "gpt2"),
        seed=seed,
    ).fit(d_train, train_emp_vars, tau_noise=tau_noise)

    ct_gate = gate.predict(cal_test_records)
    ct_oracle_stable = ct_emp_vars <= tau_noise
    ct_all_ones = np.ones(len(cal_test_records), dtype=bool)

    n_resplits = int(cfg["selective_ltt"]["n_resplits"])
    seed_start = int(cfg["selective_ltt"]["resplit_seed_start"])
    cal_frac = float(sp_cfg["cal_ratio"]) / (float(sp_cfg["cal_ratio"]) + float(sp_cfg["test_ratio"]))

    variants = {
        "full_stability_gated_ltt": (ct_gate, ct_gate, ct_hard),
        "a_ungated_ltt": (ct_all_ones, ct_all_ones, ct_hard),
        "b_oracle_cal_ungated_test": (ct_oracle_stable, ct_all_ones, ct_hard),
        "c_no_hard_slot_filter": (ct_gate, ct_gate, ct_nohard),
    }

    rows = []
    for v_name, (cal_mask, test_mask, h_mask) in variants.items():
        r_sels, viols, overall_hits = [], [], []
        for r_idx in range(n_resplits):
            cal_i, test_i = resplit_cal_test_by_session(cal_test_records, cal_fraction=cal_frac, seed=seed_start + r_idx)
            ltt_res = fixed_sequence_testing_ltt(
                ct_scores[cal_i], ct_losses[cal_i], h_mask[cal_i], grid,
                epsilon_risk=eps, delta_risk=delta, gate_mask_cal=cal_mask[cal_i],
            )
            ev = evaluate_selective_risk(
                ct_scores[test_i], ct_losses[test_i], h_mask[test_i], ltt_res.lambda_sel, gate_mask_test=test_mask[test_i]
            )
            r_sels.append(ev["r_sel"])
            viols.append(1.0 if ev["r_sel"] > eps else 0.0)
            overall_hits.append(100.0 * ev["overall_hit_rate"])

        rows.append(
            {
                "variant": v_name,
                "r_sel_mean": summarize_array(r_sels)["mean"],
                "r_sel_std": summarize_array(r_sels)["std"],
                "viol_prob": summarize_array(viols)["mean"],
                "overall_hit_pct_mean": summarize_array(overall_hits)["mean"],
                "overall_hit_pct_std": summarize_array(overall_hits)["std"],
            }
        )

    save_json({"rows": rows}, out_dir / "gating_ablation.json")
    save_csv(rows, out_dir / "gating_ablation.csv")
    print(f"[gating_ablation] Completed 4 variants -> {out_dir / 'gating_ablation.json'}")
    return {"rows": rows}


def run_betting_ablation(cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Table 3: Fixed vs empirical variance-adaptive betting schedules."""
    wp_cfg = cfg["write_path"]
    s_max = int(wp_cfg["s_max"])
    alpha_stat = float(wp_cfg["alpha_stat"])
    delta_thr = float(wp_cfg["delta_threshold"])
    c_max = float(wp_cfg["c_max"])
    n_reps = int(wp_cfg["betting_ablation_replicates"])
    fixed_lambdas = [float(x) for x in wp_cfg["betting_fixed_lambdas"]]
    regimes = wp_cfg["betting_regimes"]
    p0 = 0.50

    strategies: List[tuple[str, float | None, str]] = [(f"fixed_{lam:.2f}", lam, "fixed") for lam in fixed_lambdas]
    strategies.append(("adaptive_plugin", None, "plugin"))
    strategies.append(("adaptive_ons", None, "ons"))
    strategies.append(("adaptive_mixture", None, "mixture"))

    rows = []
    for s_name, fixed_lam, strat in strategies:
        row: Dict[str, Any] = {"strategy": s_name}
        for reg_name, true_delta in regimes.items():
            p1 = float(np.clip(p0 + float(true_delta), 0.0, 1.0))
            rej_flags = []
            rej_times = []
            for rep in range(n_reps):
                rng = np.random.default_rng(50_000 + rep)
                z = (rng.binomial(1, p1, size=s_max) - rng.binomial(1, p0, size=s_max)).astype(np.float64)
                res = run_betting_stream(
                    z, delta_threshold=delta_thr, alpha_stat=alpha_stat, c_max=c_max,
                    fixed_lambda=fixed_lam, strategy=strat,
                )
                rej_flags.append(1.0 if res["rejected"] else 0.0)
                if res["rejected"]:
                    rej_times.append(res["stopping_time"])
            rate = float(np.mean(rej_flags))
            med_tau = float(np.median(rej_times)) if rej_times else float("nan")
            if reg_name == "null":
                row["null_type1_err"] = rate
            else:
                row[f"{reg_name}_power_pct"] = 100.0 * rate
                row[f"{reg_name}_med_tau"] = med_tau
        rows.append(row)

    save_json({"rows": rows}, out_dir / "betting_ablation.json")
    save_csv(rows, out_dir / "betting_ablation.csv")
    print(f"[betting_ablation] Completed {len(rows)} strategies -> {out_dir / 'betting_ablation.json'}")
    return {"rows": rows}


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "ablations")
    cache_dir = ensure_dir(Path(cfg["cache_dir"]))
    run_gating_ablation(cfg, out_dir, cache_dir)
    run_betting_ablation(cfg, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
