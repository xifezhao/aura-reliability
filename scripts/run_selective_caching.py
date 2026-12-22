"""Read-path Selective Conformal Caching: Table 1, Figure 2, and Appendix C Gate Diagnostics.

Strictly enforces Zero Data Leakage:
- D_train (30% of sessions): trains cross-encoder s_theta, stability gate g_psi, and candidate grid Lambda.
- D_cal / D_test (70% of sessions): 1,000 independent session-level resplits for LTT calibration & evaluation.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from aura_reliability.data.loaders import load_benchmark
from aura_reliability.data.preprocessing import resplit_cal_test_by_session, session_level_split
from aura_reliability.data.rollout_collector import collect_consensus_rollouts
from aura_reliability.read_path.baselines import (
    calibrate_uncalibrated_cross_encoder,
    calibrate_unconditional_crc,
    evaluate_gptcache_baseline,
)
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


def run_benchmark_caching(
    bench_name: str,
    cfg: Dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    set_global_seed(seed)

    b_cfg = cfg["benchmarks"][bench_name]
    records = load_benchmark(bench_name, b_cfg, cache_dir)
    max_q = int(cfg["llm"].get("max_rollout_queries_per_benchmark", len(records)))
    records = records[:max_q]

    # Step 1: Collect or resume real m=5 consensus rollouts
    rollout_path = cache_dir / f"rollouts_{bench_name}.jsonl"
    rollouts = collect_consensus_rollouts(records, cfg["llm"], rollout_path, seed=seed)

    # Step 2: Encode queries with dense encoder (BGE-large-en-v1.5 or smoke TF-IDF)
    embs = encode_queries(records, encoder_name=cfg["retrieval"]["dense_encoder"])
    id_to_emb = {r.query_id: e for r, e in zip(records, embs)}

    # Step 3: Strict session-level 30/30/40 partition
    sp_cfg = cfg["splits"]
    d_train, d_cal_init, d_test_init = session_level_split(
        records,
        train_ratio=float(sp_cfg["train_ratio"]),
        cal_ratio=float(sp_cfg["cal_ratio"]),
        test_ratio=float(sp_cfg["test_ratio"]),
        seed=seed,
    )
    train_embs = np.asarray([id_to_emb[r.query_id] for r in d_train], dtype=np.float32)

    # Chronological replay on D_train for training s_theta
    top_r = int(cfg["retrieval"]["top_r"])
    train_pairs = chronological_cache_replay(d_train, train_embs, rollouts, top_r=top_r, enforce_hard_invariants=True)

    # Fit cross-encoder strictly on D_train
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
    train_losses = np.asarray([p.loss_binary for p in train_pairs], dtype=np.int64)
    train_hard = np.asarray([p.hard_pass for p in train_pairs], dtype=bool)

    # Fit candidate grid Lambda strictly on D_train
    ltt_cfg = cfg["selective_ltt"]
    grid = build_candidate_grid_from_train(
        train_scores, train_hard, grid_size=int(ltt_cfg["grid_size_M"])
    )

    # Prepare combined D_cal + D_test pool for cache-state replay (seeded strictly from D_train)
    cal_test_records = d_cal_init + d_test_init
    cal_test_embs = np.asarray([id_to_emb[r.query_id] for r in cal_test_records], dtype=np.float32)
    ct_pairs = chronological_cache_replay(
        cal_test_records,
        cal_test_embs,
        rollouts,
        top_r=top_r,
        seed_pool_records=d_train,
        seed_pool_embeddings=train_embs,
        enforce_hard_invariants=True,
    )
    ct_scores = scorer.score_pairs(ct_pairs)
    ct_losses = np.asarray([p.loss_binary for p in ct_pairs], dtype=np.int64)
    ct_hard = np.asarray([p.hard_pass for p in ct_pairs], dtype=bool)
    ct_cos = np.asarray([p.cosine_sim for p in ct_pairs], dtype=np.float64)
    ct_emp_vars = np.asarray([rollouts[r.query_id]["emp_var"] for r in cal_test_records], dtype=np.float64)

    # Train LightGBM stability gate g_psi strictly on D_train (for primary eps=0.02 -> tau_noise=0.01)
    sg_cfg = cfg["stability_gate"]
    train_emp_vars = np.asarray([rollouts[r.query_id]["emp_var"] for r in d_train], dtype=np.float64)
    primary_eps = 0.02
    tau_noise_primary = float(sg_cfg["noise_threshold_multiplier"]) * primary_eps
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
    ).fit(d_train, train_emp_vars, tau_noise=tau_noise_primary)

    train_gate_mask = gate.predict(d_train)
    ct_gate_mask = gate.predict(cal_test_records)

    # Diagnostic gate metrics on held-out D_test_init
    test_init_offset = len(d_cal_init)
    gate_diag = gate.evaluate_diagnostics(
        d_test_init,
        ct_emp_vars[test_init_offset:],
        tau_noise=tau_noise_primary,
    )

    # Run 1,000 independent session-level resplits of D_cal / D_test
    n_resplits = int(ltt_cfg["n_resplits"])
    seed_start = int(ltt_cfg["resplit_seed_start"])
    delta_nom = float(ltt_cfg["delta_risk"])
    cal_frac = float(sp_cfg["cal_ratio"]) / (float(sp_cfg["cal_ratio"]) + float(sp_cfg["test_ratio"]))
    tau_cos_primary = float(cfg["retrieval"]["gptcache_primary_tau"])

    table_rows: List[Dict[str, Any]] = []
    webarena_trials_rows: List[Dict[str, Any]] = []

    for eps in [float(e) for e in ltt_cfg["epsilon_risk_list"]]:
        # Static uncalibrated threshold fitted strictly on D_train
        lam_uncal = calibrate_uncalibrated_cross_encoder(
            train_scores, train_losses, train_hard, grid, epsilon_risk=eps, gate_mask_train=train_gate_mask
        )

        metrics_by_method: Dict[str, Dict[str, List[float]]] = {
            m: {"r_sel": [], "viol": [], "hit": []}
            for m in ["gptcache", "uncalibrated_ce", "uncond_crc", "stability_gated_ltt"]
        }

        for r_idx in range(n_resplits):
            cal_i, test_i = resplit_cal_test_by_session(cal_test_records, cal_fraction=cal_frac, seed=seed_start + r_idx)

            # 1. GPTCache (raw cosine threshold)
            ev_gpt = evaluate_gptcache_baseline(
                ct_cos[test_i], ct_losses[test_i], tau_cos=tau_cos_primary, gate_mask_test=ct_gate_mask[test_i]
            )
            metrics_by_method["gptcache"]["r_sel"].append(ev_gpt["r_sel"])
            metrics_by_method["gptcache"]["viol"].append(1.0 if ev_gpt["r_sel"] > eps else 0.0)
            metrics_by_method["gptcache"]["hit"].append(100.0 * ev_gpt["gated_hit_rate"])

            # 2. Uncalibrated Cross-Encoder
            ev_uncal = evaluate_selective_risk(
                ct_scores[test_i], ct_losses[test_i], ct_hard[test_i], lam_uncal, gate_mask_test=ct_gate_mask[test_i]
            )
            metrics_by_method["uncalibrated_ce"]["r_sel"].append(ev_uncal["r_sel"])
            metrics_by_method["uncalibrated_ce"]["viol"].append(1.0 if ev_uncal["r_sel"] > eps else 0.0)
            metrics_by_method["uncalibrated_ce"]["hit"].append(100.0 * ev_uncal["gated_hit_rate"])

            # 3. Standard Unconditional CRC (calibrated on full D_cal, no conditioning)
            lam_crc = calibrate_unconditional_crc(
                ct_scores[cal_i], ct_losses[cal_i], ct_hard[cal_i], grid, epsilon_risk=eps
            )
            ev_crc = evaluate_selective_risk(
                ct_scores[test_i], ct_losses[test_i], ct_hard[test_i], lam_crc, gate_mask_test=ct_gate_mask[test_i]
            )
            metrics_by_method["uncond_crc"]["r_sel"].append(ev_crc["r_sel"])
            metrics_by_method["uncond_crc"]["viol"].append(1.0 if ev_crc["r_sel"] > eps else 0.0)
            metrics_by_method["uncond_crc"]["hit"].append(100.0 * ev_crc["gated_hit_rate"])

            # 4. Stability-Gated LTT (Ours, Algorithm 1)
            ltt_res = fixed_sequence_testing_ltt(
                ct_scores[cal_i],
                ct_losses[cal_i],
                ct_hard[cal_i],
                grid,
                epsilon_risk=eps,
                delta_risk=delta_nom,
                gate_mask_cal=ct_gate_mask[cal_i],
            )
            ev_ours = evaluate_selective_risk(
                ct_scores[test_i], ct_losses[test_i], ct_hard[test_i], ltt_res.lambda_sel, gate_mask_test=ct_gate_mask[test_i]
            )
            metrics_by_method["stability_gated_ltt"]["r_sel"].append(ev_ours["r_sel"])
            metrics_by_method["stability_gated_ltt"]["viol"].append(1.0 if ev_ours["r_sel"] > eps else 0.0)
            metrics_by_method["stability_gated_ltt"]["hit"].append(100.0 * ev_ours["gated_hit_rate"])

            if bench_name == "webarena" and abs(eps - 0.02) < 1e-9:
                webarena_trials_rows.append(
                    {
                        "trial": r_idx,
                        "ours_r_sel": ev_ours["r_sel"],
                        "uncalibrated_r_sel": ev_uncal["r_sel"],
                        "uncond_crc_r_sel": ev_crc["r_sel"],
                    }
                )

        for method_name, mvals in metrics_by_method.items():
            table_rows.append(
                {
                    "benchmark": bench_name,
                    "epsilon_risk": eps,
                    "method": method_name,
                    "r_sel_mean": summarize_array(mvals["r_sel"])["mean"],
                    "r_sel_std": summarize_array(mvals["r_sel"])["std"],
                    "viol_prob": summarize_array(mvals["viol"])["mean"],
                    "hit_pct_mean": summarize_array(mvals["hit"])["mean"],
                    "hit_pct_std": summarize_array(mvals["hit"])["std"],
                }
            )

    # Delta sweep for Figure 2(a) at epsilon = 0.02
    delta_sweep_rows = []
    for d_val in [float(d) for d in ltt_cfg["delta_sweep"]]:
        viols = []
        for r_idx in range(n_resplits):
            cal_i, test_i = resplit_cal_test_by_session(cal_test_records, cal_fraction=cal_frac, seed=seed_start + r_idx)
            ltt_res = fixed_sequence_testing_ltt(
                ct_scores[cal_i],
                ct_losses[cal_i],
                ct_hard[cal_i],
                grid,
                epsilon_risk=0.02,
                delta_risk=d_val,
                gate_mask_cal=ct_gate_mask[cal_i],
            )
            ev = evaluate_selective_risk(
                ct_scores[test_i], ct_losses[test_i], ct_hard[test_i], ltt_res.lambda_sel, gate_mask_test=ct_gate_mask[test_i]
            )
            viols.append(1.0 if ev["r_sel"] > 0.02 else 0.0)
        delta_sweep_rows.append({"benchmark": bench_name, "delta_risk": d_val, "viol_prob": float(np.mean(viols))})

    if webarena_trials_rows:
        save_csv(webarena_trials_rows, out_dir / "webarena_rsel_trials.csv")

    return {
        "benchmark": bench_name,
        "n_records": len(records),
        "n_train": len(d_train),
        "n_cal_test": len(cal_test_records),
        "gate_diagnostics": gate_diag,
        "table_rows": table_rows,
        "delta_sweep": delta_sweep_rows,
    }


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "caching")
    cache_dir = ensure_dir(Path(cfg["cache_dir"]))

    all_rows: List[Dict[str, Any]] = []
    all_delta_sweep: List[Dict[str, Any]] = []
    gate_diags: Dict[str, Any] = {}

    for bench in ["webarena", "agentbench", "swebench_lite"]:
        print(f"[run_selective_caching] Running benchmark: {bench}")
        res = run_benchmark_caching(bench, cfg, out_dir, cache_dir)
        all_rows.extend(res["table_rows"])
        all_delta_sweep.extend(res["delta_sweep"])
        gate_diags[bench] = {
            "n_records": res["n_records"],
            "n_train": res["n_train"],
            "n_cal_test": res["n_cal_test"],
            **res["gate_diagnostics"],
        }

    save_json({"rows": all_rows}, out_dir / "selective_calibration.json")
    save_csv(all_rows, out_dir / "selective_calibration.csv")
    save_json({"rows": all_delta_sweep}, out_dir / "delta_sweep.json")
    save_csv(all_delta_sweep, out_dir / "delta_sweep.csv")
    save_json(gate_diags, out_dir / "gate_diagnostics.json")
    print(f"[run_selective_caching] Completed all 3 benchmarks -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
