"""Real serving TTFT & control-plane latency profiling -> Figure 3 & Sec. 7.3 / 8.2."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from aura_reliability.data.loaders import load_benchmark
from aura_reliability.data.preprocessing import session_level_split
from aura_reliability.data.rollout_collector import collect_consensus_rollouts
from aura_reliability.read_path.baselines import calibrate_unconditional_crc, evaluate_gptcache_baseline
from aura_reliability.read_path.cross_encoder import NonSubstitutabilityScorer
from aura_reliability.read_path.retrieval import chronological_cache_replay, encode_queries
from aura_reliability.read_path.selective_ltt import (
    build_candidate_grid_from_train,
    evaluate_selective_risk,
    fixed_sequence_testing_ltt,
)
from aura_reliability.read_path.stability_gate import DeployableStabilityGate
from aura_reliability.serving.profiler import profile_control_plane_latency, profile_llm_ttft
from aura_reliability.utils.io import ensure_dir, load_config, save_csv, save_json
from aura_reliability.utils.seed import set_global_seed


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    seed = int(cfg["seed"])
    set_global_seed(seed)

    out_dir = ensure_dir(Path(cfg["output_dir"]) / "serving")
    cache_dir = ensure_dir(Path(cfg["cache_dir"]))

    pareto_rows: List[Dict[str, Any]] = []
    latency_summary: Dict[str, Any] = {}

    for bench in ["webarena", "agentbench"]:
        records = load_benchmark(bench, cfg["benchmarks"][bench], cache_dir)
        max_q = int(cfg["llm"].get("max_rollout_queries_per_benchmark", len(records)))
        records = records[:max_q]

        rollouts = collect_consensus_rollouts(records, cfg["llm"], cache_dir / f"rollouts_{bench}.jsonl", seed=seed)
        embs = encode_queries(records, encoder_name=cfg["retrieval"]["dense_encoder"])
        id_to_emb = {r.query_id: e for r, e in zip(records, embs)}

        sp = cfg["splits"]
        d_train, d_cal, d_test = session_level_split(
            records, float(sp["train_ratio"]), float(sp["cal_ratio"]), float(sp["test_ratio"]), seed=seed
        )
        tr_embs = np.asarray([id_to_emb[r.query_id] for r in d_train], dtype=np.float32)
        cal_embs = np.asarray([id_to_emb[r.query_id] for r in d_cal], dtype=np.float32)
        te_embs = np.asarray([id_to_emb[r.query_id] for r in d_test], dtype=np.float32)

        top_r = int(cfg["retrieval"]["top_r"])
        tr_pairs = chronological_cache_replay(d_train, tr_embs, rollouts, top_r=top_r, enforce_hard_invariants=True)
        cal_pairs = chronological_cache_replay(
            d_cal, cal_embs, rollouts, top_r=top_r, seed_pool_records=d_train, seed_pool_embeddings=tr_embs
        )
        te_pairs = chronological_cache_replay(
            d_test,
            te_embs,
            rollouts,
            top_r=top_r,
            seed_pool_records=d_train + d_cal,
            seed_pool_embeddings=np.vstack([tr_embs, cal_embs]),
        )

        ce_cfg = cfg["cross_encoder"]
        scorer = NonSubstitutabilityScorer(
            model_id=ce_cfg["model_id"],
            epochs=int(ce_cfg["epochs"]),
            batch_size=int(ce_cfg["batch_size"]),
            learning_rate=float(ce_cfg["learning_rate"]),
            max_length=int(ce_cfg["max_length"]),
            seed=seed,
        ).fit(tr_pairs)

        tr_scores = scorer.score_pairs(tr_pairs)
        tr_hard = np.asarray([p.hard_pass for p in tr_pairs], dtype=bool)
        grid = build_candidate_grid_from_train(tr_scores, tr_hard, grid_size=int(cfg["selective_ltt"]["grid_size_M"]))

        cal_scores = scorer.score_pairs(cal_pairs)
        cal_losses = np.asarray([p.loss_binary for p in cal_pairs], dtype=np.int64)
        cal_hard = np.asarray([p.hard_pass for p in cal_pairs], dtype=bool)

        te_scores = scorer.score_pairs(te_pairs)
        te_losses = np.asarray([p.loss_binary for p in te_pairs], dtype=np.int64)
        te_hard = np.asarray([p.hard_pass for p in te_pairs], dtype=bool)
        te_cos = np.asarray([p.cosine_sim for p in te_pairs], dtype=np.float64)

        sg_cfg = cfg["stability_gate"]
        tr_vars = np.asarray([rollouts[r.query_id]["emp_var"] for r in d_train], dtype=np.float64)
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
        ).fit(d_train, tr_vars, tau_noise=float(sg_cfg["noise_threshold_multiplier"]) * 0.02)

        cal_gate = gate.predict(d_cal)
        te_gate = gate.predict(d_test)

        # Profile real control-plane & LLM TTFT latencies
        cp_lat = profile_control_plane_latency(gate, scorer, te_pairs, np.vstack([tr_embs, cal_embs]), te_embs)
        llm_lat = profile_llm_ttft(d_test, cfg["llm"], n_samples=25)
        latency_summary[bench] = {"control_plane": cp_lat, "llm_ttft": llm_lat}

        t_uncached = llm_lat["uncached_ttft_median_ms"]
        t_kv = llm_lat["kv_cached_ttft_median_ms"]
        t_cp = cp_lat["total_control_plane_median_ms"]
        t_full = llm_lat["full_gen_median_ms"]

        # Uncached baseline (reference exact-match consensus accuracy = 100% of base LLM consensus)
        base_acc = float(100.0 * np.mean([1.0 - rollouts[r.query_id]["emp_var"] for r in d_test]))
        pareto_rows.append(
            {
                "benchmark": bench,
                "method": "uncached_llm",
                "param": "none",
                "effective_ttft_ms": t_uncached,
                "ttft_speedup": 1.0,
                "e2e_speedup": 1.0,
                "task_accuracy_pct": base_acc,
                "overall_hit_pct": 0.0,
                "r_sel": 0.0,
            }
        )

        # Sweep calibrated methods across epsilon_risk
        delta_nom = float(cfg["selective_ltt"]["delta_risk"])
        for eps in [float(e) for e in cfg["selective_ltt"]["epsilon_risk_list"]]:
            # Stability-Gated LTT + KV Reuse
            ltt_res = fixed_sequence_testing_ltt(
                cal_scores, cal_losses, cal_hard, grid, epsilon_risk=eps, delta_risk=delta_nom, gate_mask_cal=cal_gate
            )
            ev_ours = evaluate_selective_risk(te_scores, te_losses, te_hard, ltt_res.lambda_sel, gate_mask_test=te_gate)
            h_rate = ev_ours["overall_hit_rate"]
            eff_ttft = t_cp + (1.0 - h_rate) * t_kv
            eff_e2e = t_cp + (1.0 - h_rate) * (t_full - (t_uncached - t_kv))
            acc = base_acc * (1.0 - h_rate * ev_ours["r_sel"])
            pareto_rows.append(
                {
                    "benchmark": bench,
                    "method": "stability_gated_ltt_kv",
                    "param": f"eps={eps}",
                    "effective_ttft_ms": float(eff_ttft),
                    "ttft_speedup": float(t_uncached / max(eff_ttft, 1e-6)),
                    "e2e_speedup": float(t_full / max(eff_e2e, 1e-6)),
                    "task_accuracy_pct": float(acc),
                    "overall_hit_pct": float(100.0 * h_rate),
                    "r_sel": float(ev_ours["r_sel"]),
                }
            )

            # Unconditional CRC
            lam_crc = calibrate_unconditional_crc(cal_scores, cal_losses, cal_hard, grid, epsilon_risk=eps)
            ev_crc = evaluate_selective_risk(te_scores, te_losses, te_hard, lam_crc, gate_mask_test=None)
            h_crc = ev_crc["overall_hit_rate"]
            eff_ttft_crc = t_cp + (1.0 - h_crc) * t_uncached
            eff_e2e_crc = t_cp + (1.0 - h_crc) * t_full
            acc_crc = base_acc * (1.0 - h_crc * ev_crc["r_sel"])
            pareto_rows.append(
                {
                    "benchmark": bench,
                    "method": "uncond_crc",
                    "param": f"eps={eps}",
                    "effective_ttft_ms": float(eff_ttft_crc),
                    "ttft_speedup": float(t_uncached / max(eff_ttft_crc, 1e-6)),
                    "e2e_speedup": float(t_full / max(eff_e2e_crc, 1e-6)),
                    "task_accuracy_pct": float(acc_crc),
                    "overall_hit_pct": float(100.0 * h_crc),
                    "r_sel": float(ev_crc["r_sel"]),
                }
            )

        # Sweep GPTCache cosine thresholds
        for tau in [float(x) for x in cfg["retrieval"]["gptcache_thresholds"]]:
            ev_g = evaluate_gptcache_baseline(te_cos, te_losses, tau_cos=tau, gate_mask_test=None)
            h_g = ev_g["overall_hit_rate"]
            eff_ttft_g = cp_lat["retrieval_filter_median_ms"] + (1.0 - h_g) * t_uncached
            eff_e2e_g = cp_lat["retrieval_filter_median_ms"] + (1.0 - h_g) * t_full
            acc_g = base_acc * (1.0 - h_g * ev_g["r_sel"])
            pareto_rows.append(
                {
                    "benchmark": bench,
                    "method": "gptcache",
                    "param": f"tau={tau}",
                    "effective_ttft_ms": float(eff_ttft_g),
                    "ttft_speedup": float(t_uncached / max(eff_ttft_g, 1e-6)),
                    "e2e_speedup": float(t_full / max(eff_e2e_g, 1e-6)),
                    "task_accuracy_pct": float(acc_g),
                    "overall_hit_pct": float(100.0 * h_g),
                    "r_sel": float(ev_g["r_sel"]),
                }
            )

    save_json({"rows": pareto_rows}, out_dir / "pareto_ttft.json")
    save_csv(pareto_rows, out_dir / "pareto_ttft.csv")
    save_json(latency_summary, out_dir / "control_plane_latency.json")
    print(f"[run_serving_latency] Saved Pareto & latency profiling results -> {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
