"""Write-path experiments: Fig. 4 (Type-I Peeking), Fig. 5 (Online FDR e-LOND), Sec. 7.4 (Holdout CUSUM)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from aura_reliability.utils.io import CheckpointManager, ensure_dir, load_config, save_csv, save_json, summarize_array
from aura_reliability.write_path.baselines import (
    benjamini_hochberg,
    fixed_horizon_ttest_pvalue,
    run_peeked_beta_binomial,
    run_peeked_ttest,
)
from aura_reliability.write_path.betting_martingale import invert_betting_lcb, run_betting_stream
from aura_reliability.write_path.cusum import HoldoutCUSUM, calibrate_cusum_threshold_arl0
from aura_reliability.write_path.elond import ELONDController


def run_type1_peeking_experiment(wp_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Figure 4: Cumulative Type-I error rate under continuous peeking (boundary null Delta = delta_threshold)."""
    n_trials = int(wp_cfg["peeking_trials"])
    horizon = int(wp_cfg["peeking_horizon"])
    checkpoints = [int(c) for c in wp_cfg["peeking_checkpoints"]]
    delta_thr = float(wp_cfg["delta_threshold"])
    alpha_stat = float(wp_cfg["alpha_stat"])
    c_max = float(wp_cfg["c_max"])
    p0 = float(wp_cfg["peeking_p0"])
    p1 = float(np.clip(p0 + delta_thr, 0.0, 1.0))

    stop_ttest: List[int] = []
    stop_beta: List[int] = []
    stop_bet: List[int] = []

    for seed in range(n_trials):
        rng = np.random.default_rng(seed)
        y1 = rng.binomial(1, p1, size=horizon)
        y0 = rng.binomial(1, p0, size=horizon)
        z = (y1 - y0).astype(np.float64)

        r_tt = run_peeked_ttest(z, delta_threshold=delta_thr, alpha_stat=alpha_stat, min_samples=10)
        stop_ttest.append(r_tt["stopping_time"] if r_tt["rejected"] else horizon + 1)

        r_bb = run_peeked_beta_binomial(y1, y0, delta_threshold=delta_thr, alpha_stat=alpha_stat, min_samples=10)
        stop_beta.append(r_bb["stopping_time"] if r_bb["rejected"] else horizon + 1)

        r_bm = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=alpha_stat, c_max=c_max, strategy="mixture")
        stop_bet.append(r_bm["stopping_time"] if r_bm["rejected"] else horizon + 1)

    st_tt = np.asarray(stop_ttest)
    st_bb = np.asarray(stop_beta)
    st_bm = np.asarray(stop_bet)

    rows = []
    for s in checkpoints:
        rows.append(
            {
                "horizon_S": s,
                "fixed_ttest_pct": float(100.0 * np.mean(st_tt <= s)),
                "beta_binomial_pct": float(100.0 * np.mean(st_bb <= s)),
                "betting_supermartingale_pct": float(100.0 * np.mean(st_bm <= s)),
            }
        )

    payload = {
        "config": {
            "n_trials": n_trials,
            "horizon": horizon,
            "delta_threshold": delta_thr,
            "alpha_stat": alpha_stat,
            "p0": p0,
        },
        "checkpoints": rows,
    }
    save_json(payload, out_dir / "type1_peeking.json")
    save_csv(rows, out_dir / "type1_peeking.csv")
    print(f"[type1_peeking] S={horizon}: t-test={rows[-1]['fixed_ttest_pct']:.2f}%, "
          f"BetaBin={rows[-1]['beta_binomial_pct']:.2f}%, Ours={rows[-1]['betting_supermartingale_pct']:.2f}%")
    return payload


def run_online_fdr_elond_experiment(wp_cfg: Dict[str, Any], out_dir: Path, resume: bool = True) -> Dict[str, Any]:
    """Figure 5: Online FDR & True Discoveries over T=2,000 candidates (200 replicates, shared difficulty)."""
    T = int(wp_cfg["elond_num_skills"])
    null_frac = float(wp_cfg["elond_null_fraction"])
    n_reps = int(wp_cfg["elond_replicates"])
    checkpoints = [int(c) for c in wp_cfg["elond_checkpoints"]]
    s_max = int(wp_cfg["s_max"])
    delta_thr = float(wp_cfg["delta_threshold"])
    alpha_stat = float(wp_cfg["alpha_stat"])
    c_max = float(wp_cfg["c_max"])
    shared_std = float(wp_cfg["elond_shared_difficulty_std"])

    ckpt = CheckpointManager(out_dir / "online_fdr_elond_ckpt.json")
    if resume and ckpt.exists():
        state = ckpt.load()
        done_reps = int(state["done_reps"])
        rep_records = state["rep_records"]
    else:
        done_reps = 0
        rep_records = []

    methods = ["offline_bh_peeked", "unadj_martingale", "elond_slow", "elond_quadratic", "oracle_bh"]

    for rep in range(done_reps, n_reps):
        rng = np.random.default_rng(rep)
        n_null = int(round(T * null_frac))
        n_alt = T - n_null
        is_null = np.array([True] * n_null + [False] * n_alt)
        rng.shuffle(is_null)

        # True uplifts: nulls in [-0.02, 0.02], beneficial in [0.08, 0.15]
        deltas = np.where(
            is_null,
            rng.uniform(-0.02, delta_thr, size=T),
            rng.uniform(0.08, 0.15, size=T),
        )

        # Shared session difficulty factor inducing cross-hypothesis dependence across overlapping windows
        block_size = 20
        n_blocks = (T + block_size - 1) // block_size
        block_shifts = rng.normal(0.0, shared_std, size=(n_blocks, s_max))

        elond_quad = ELONDController(alpha_stat=alpha_stat, schedule="quadratic")
        elond_slow = ELONDController(alpha_stat=alpha_stat, schedule="slow")

        dec_unadj = np.zeros(T, dtype=np.int64)
        dec_quad = np.zeros(T, dtype=np.int64)
        dec_slow = np.zeros(T, dtype=np.int64)
        peeked_pvals = np.ones(T, dtype=np.float64)
        oracle_pvals = np.ones(T, dtype=np.float64)

        for t_idx in range(T):
            b_idx = t_idx // block_size
            p0_vec = np.clip(0.50 + block_shifts[b_idx], 0.10, 0.85)
            p1_vec = np.clip(p0_vec + deltas[t_idx], 0.05, 0.98)
            y0 = rng.binomial(1, p0_vec)
            y1 = rng.binomial(1, p1_vec)
            z = (y1 - y0).astype(np.float64)

            # 1. e-LOND (quadratic) with ONS predictable betting
            alpha_q = elond_quad.next_threshold()
            res_q = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=max(alpha_q, 1e-12), c_max=c_max, strategy="mixture")
            d_q, _ = elond_quad.step(res_q["e_value"])
            dec_quad[t_idx] = d_q

            # 2. e-LOND (slow) with ONS predictable betting
            alpha_s = elond_slow.next_threshold()
            res_s = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=max(alpha_s, 1e-12), c_max=c_max, strategy="mixture")
            d_s, _ = elond_slow.step(res_s["e_value"])
            dec_slow[t_idx] = d_s

            # 3. Unadjusted single-skill martingale (fixed alpha_stat)
            res_u = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=alpha_stat, c_max=c_max, strategy="mixture")
            dec_unadj[t_idx] = 1 if res_u["rejected"] else 0

            # 4. Peeked p-value & Oracle fixed-horizon p-value
            res_tt = run_peeked_ttest(z, delta_threshold=delta_thr, alpha_stat=alpha_stat, min_samples=10)
            peeked_pvals[t_idx] = res_tt["min_pvalue"]
            oracle_pvals[t_idx] = fixed_horizon_ttest_pvalue(z, delta_threshold=delta_thr)

        # Evaluate metrics at each checkpoint
        rep_entry: Dict[str, Any] = {"rep": rep, "checkpoints": {}}
        for cp in checkpoints:
            cp_null = is_null[:cp]
            dec_bh_peek = benjamini_hochberg(peeked_pvals[:cp], alpha=alpha_stat).astype(np.int64)
            dec_bh_oracle = benjamini_hochberg(oracle_pvals[:cp], alpha=alpha_stat).astype(np.int64)

            decs_map = {
                "offline_bh_peeked": dec_bh_peek,
                "unadj_martingale": dec_unadj[:cp],
                "elond_slow": dec_slow[:cp],
                "elond_quadratic": dec_quad[:cp],
                "oracle_bh": dec_bh_oracle,
            }
            cp_res = {}
            for m in methods:
                d = decs_map[m]
                total_r = int(np.sum(d))
                false_r = int(np.sum(d[cp_null]))
                true_r = int(np.sum(d[~cp_null]))
                fdp = float(false_r / max(1, total_r))
                cp_res[m] = {"fdp": fdp, "true_discoveries": true_r, "total_discoveries": total_r}
            rep_entry["checkpoints"][str(cp)] = cp_res

        rep_records.append(rep_entry)
        if (rep + 1) % 20 == 0 or (rep + 1) == n_reps:
            ckpt.save({"done_reps": rep + 1, "rep_records": rep_records})

    # Aggregate across replicates
    summary_rows = []
    for cp in checkpoints:
        row: Dict[str, Any] = {"skill_index_t": cp}
        for m in methods:
            fdps = [r["checkpoints"][str(cp)][m]["fdp"] for r in rep_records]
            tds = [r["checkpoints"][str(cp)][m]["true_discoveries"] for r in rep_records]
            row[f"{m}_fdr_mean"] = summarize_array(fdps)["mean"]
            row[f"{m}_fdr_ci95"] = summarize_array(fdps)["ci95"]
            row[f"{m}_td_mean"] = summarize_array(tds)["mean"]
            row[f"{m}_td_ci95"] = summarize_array(tds)["ci95"]
        summary_rows.append(row)

    payload = {
        "config": {
            "T": T,
            "null_fraction": null_frac,
            "n_replicates": n_reps,
            "s_max": s_max,
            "alpha_stat": alpha_stat,
            "delta_threshold": delta_thr,
        },
        "summary": summary_rows,
    }
    save_json(payload, out_dir / "online_fdr_elond.json")
    save_csv(summary_rows, out_dir / "online_fdr_elond.csv")
    last = summary_rows[-1]
    print(f"[online_fdr_elond] T={T}: BH_peek={last['offline_bh_peeked_fdr_mean']:.3f}, "
          f"Unadj={last['unadj_martingale_fdr_mean']:.3f}, "
          f"eLOND_slow={last['elond_slow_fdr_mean']:.3f} (TD={last['elond_slow_td_mean']:.1f}), "
          f"eLOND_quad={last['elond_quadratic_fdr_mean']:.3f} (TD={last['elond_quadratic_td_mean']:.1f})")
    return payload


def run_cusum_drift_experiment(wp_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Section 7.4: Holdout CUSUM drift detection anchored at LCB_promote vs unadjusted sample mean."""
    ccfg = wp_cfg["cusum"]
    delta_thr = float(wp_cfg["delta_threshold"])
    alpha_stat = float(wp_cfg["alpha_stat"])
    c_max = float(wp_cfg["c_max"])
    s_max = int(wp_cfg["s_max"])

    alpha_lcb = float(ccfg["alpha_lcb"])
    gamma_cusum = float(ccfg["gamma_cusum"])
    target_arl0 = int(ccfg["target_arl0"])
    pre_delta = float(ccfg["pre_drift_delta"])
    post_delta = float(ccfg["post_drift_delta"])
    n_reps = int(ccfg["n_replicates"])
    stat_h = int(ccfg["stationary_horizon"])
    drift_h = int(ccfg["post_drift_horizon"])

    p0 = 0.50
    p1_pre = float(np.clip(p0 + pre_delta, 0.0, 1.0))
    p1_post = float(np.clip(p0 + post_delta, 0.0, 1.0))

    h_alarm = calibrate_cusum_threshold_arl0(
        gamma_cusum=gamma_cusum,
        target_arl0=target_arl0,
        p0=p0,
        delta_true=pre_delta,
        n_sims=300,
        seed=42,
    )

    lcb_delays: List[int] = []
    lcb_false_alarms = 0
    mean_false_alarms = 0
    mean_delays: List[int] = []
    promoted_count = 0

    for rep in range(n_reps):
        rng = np.random.default_rng(10_000 + rep)
        # Step 1: Promotion trial under true uplift pre_delta
        y1 = rng.binomial(1, p1_pre, size=s_max)
        y0 = rng.binomial(1, p0, size=s_max)
        z_trial = (y1 - y0).astype(np.float64)
        res = run_betting_stream(z_trial, delta_threshold=delta_thr, alpha_stat=alpha_stat, c_max=c_max, strategy="mixture")
        if not res["rejected"]:
            continue
        promoted_count += 1
        tau = res["stopping_time"]
        z_obs = z_trial[:tau]
        delta_hat_mean = float(np.mean(z_obs))
        delta_lcb = invert_betting_lcb(z_obs, alpha_lcb=alpha_lcb, c_max=c_max, strategy="mixture")

        # Step 2: Stationary holdout stream (no drift)
        z_stat = (rng.binomial(1, p1_pre, size=stat_h) - rng.binomial(1, p0, size=stat_h)).astype(np.float64)
        c_lcb_stat = HoldoutCUSUM(delta_baseline=delta_lcb, gamma_cusum=gamma_cusum, alarm_threshold_h=h_alarm)
        if c_lcb_stat.run_stream(z_stat) is not None:
            lcb_false_alarms += 1

        c_mean_stat = HoldoutCUSUM(delta_baseline=delta_hat_mean, gamma_cusum=gamma_cusum, alarm_threshold_h=h_alarm)
        if c_mean_stat.run_stream(z_stat) is not None:
            mean_false_alarms += 1

        # Step 3: Post-drift holdout stream (abrupt shift to post_delta)
        z_drift = (rng.binomial(1, p1_post, size=drift_h) - rng.binomial(1, p0, size=drift_h)).astype(np.float64)
        c_lcb_drift = HoldoutCUSUM(delta_baseline=delta_lcb, gamma_cusum=gamma_cusum, alarm_threshold_h=h_alarm)
        d_lcb = c_lcb_drift.run_stream(z_drift)
        if d_lcb is not None:
            lcb_delays.append(d_lcb)

        c_mean_drift = HoldoutCUSUM(delta_baseline=delta_hat_mean, gamma_cusum=gamma_cusum, alarm_threshold_h=h_alarm)
        d_mean = c_mean_drift.run_stream(z_drift)
        if d_mean is not None:
            mean_delays.append(d_mean)

    denom = max(1, promoted_count)
    payload = {
        "alarm_threshold_h": h_alarm,
        "target_arl0": target_arl0,
        "promoted_count": promoted_count,
        "lcb_anchored": {
            "stationary_false_alarm_rate_pct": float(100.0 * lcb_false_alarms / denom),
            "detection_delay": summarize_array(lcb_delays),
            "detection_rate": float(len(lcb_delays) / denom),
        },
        "mean_anchored": {
            "stationary_false_alarm_rate_pct": float(100.0 * mean_false_alarms / denom),
            "detection_delay": summarize_array(mean_delays),
            "detection_rate": float(len(mean_delays) / denom),
        },
    }
    save_json(payload, out_dir / "cusum_drift.json")
    print(f"[cusum_drift] h={h_alarm:.2f} | LCB: FA={payload['lcb_anchored']['stationary_false_alarm_rate_pct']:.2f}%, "
          f"MedDelay={payload['lcb_anchored']['detection_delay']['median']:.1f} | "
          f"Mean: FA={payload['mean_anchored']['stationary_false_alarm_rate_pct']:.2f}%")
    return payload


def run_elond_budget_sensitivity(wp_cfg: Dict[str, Any], out_dir: Path) -> Dict[str, Any]:
    """Fig. 5(c) / Power-Budget Sensitivity: e-LOND FDR & True Discovery Recall vs S_max in {400, 1000, 2000}."""
    T = int(wp_cfg["elond_num_skills"])
    null_frac = float(wp_cfg["elond_null_fraction"])
    delta_thr = float(wp_cfg["delta_threshold"])
    alpha_stat = float(wp_cfg["alpha_stat"])
    c_max = float(wp_cfg["c_max"])
    shared_std = float(wp_cfg["elond_shared_difficulty_std"])
    budgets = [400, 1000, 2000]
    n_reps = 50
    n_alt = T - int(round(T * null_frac))

    rows = []
    for s_max in budgets:
        fdr_slow, td_slow, fdr_quad, td_quad, fdr_ora, td_ora = [], [], [], [], [], []
        for rep in range(n_reps):
            rng = np.random.default_rng(50_000 + s_max * 10 + rep)
            n_null = T - n_alt
            is_null = np.array([True] * n_null + [False] * n_alt)
            rng.shuffle(is_null)
            deltas = np.where(is_null, rng.uniform(-0.02, delta_thr, size=T), rng.uniform(0.08, 0.15, size=T))
            block_size = 20
            n_blocks = (T + block_size - 1) // block_size
            block_shifts = rng.normal(0.0, shared_std, size=(n_blocks, s_max))

            elond_q = ELONDController(alpha_stat=alpha_stat, schedule="quadratic")
            elond_s = ELONDController(alpha_stat=alpha_stat, schedule="slow")
            dec_q = np.zeros(T, dtype=np.int64)
            dec_s = np.zeros(T, dtype=np.int64)
            ora_p = np.ones(T, dtype=np.float64)

            for t_idx in range(T):
                b_idx = t_idx // block_size
                p0_vec = np.clip(0.50 + block_shifts[b_idx], 0.10, 0.85)
                p1_vec = np.clip(p0_vec + deltas[t_idx], 0.05, 0.98)
                z = (rng.binomial(1, p1_vec) - rng.binomial(1, p0_vec)).astype(np.float64)

                aq = elond_q.next_threshold()
                rq = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=max(aq, 1e-12), c_max=c_max, strategy="mixture")
                dec_q[t_idx], _ = elond_q.step(rq["e_value"])

                as_ = elond_s.next_threshold()
                rs = run_betting_stream(z, delta_threshold=delta_thr, alpha_stat=max(as_, 1e-12), c_max=c_max, strategy="mixture")
                dec_s[t_idx], _ = elond_s.step(rs["e_value"])

                ora_p[t_idx] = fixed_horizon_ttest_pvalue(z, delta_threshold=delta_thr)

            dec_o = benjamini_hochberg(ora_p, alpha=alpha_stat).astype(np.int64)
            for dec, fl, tl in [(dec_s, fdr_slow, td_slow), (dec_q, fdr_quad, td_quad), (dec_o, fdr_ora, td_ora)]:
                tot = int(np.sum(dec))
                fl.append(float(np.sum(dec[is_null]) / max(1, tot)))
                tl.append(int(np.sum(dec[~is_null])))

        rows.append(
            {
                "s_max": s_max,
                "n_true_beneficial": n_alt,
                "elond_slow_fdr_mean": summarize_array(fdr_slow)["mean"],
                "elond_slow_td_mean": summarize_array(td_slow)["mean"],
                "elond_slow_recall_pct": float(100.0 * np.mean(td_slow) / n_alt),
                "elond_quad_fdr_mean": summarize_array(fdr_quad)["mean"],
                "elond_quad_td_mean": summarize_array(td_quad)["mean"],
                "elond_quad_recall_pct": float(100.0 * np.mean(td_quad) / n_alt),
                "oracle_bh_fdr_mean": summarize_array(fdr_ora)["mean"],
                "oracle_bh_td_mean": summarize_array(td_ora)["mean"],
                "oracle_bh_recall_pct": float(100.0 * np.mean(td_ora) / n_alt),
            }
        )
        print(
            f"[elond_budget] S_max={s_max}: slow FDR={rows[-1]['elond_slow_fdr_mean']:.4f} "
            f"TD={rows[-1]['elond_slow_td_mean']:.1f}/{n_alt} ({rows[-1]['elond_slow_recall_pct']:.1f}%) | "
            f"quad TD={rows[-1]['elond_quad_td_mean']:.1f} ({rows[-1]['elond_quad_recall_pct']:.1f}%) | "
            f"oracle_bh TD={rows[-1]['oracle_bh_td_mean']:.1f} ({rows[-1]['oracle_bh_recall_pct']:.1f}%)"
        )

    payload = {"config": {"T": T, "null_fraction": null_frac, "n_replicates": n_reps, "budgets": budgets}, "summary": rows}
    save_json(payload, out_dir / "elond_budget_sensitivity.json")
    save_csv(rows, out_dir / "elond_budget_sensitivity.csv")
    return payload


def main(config_path: str, resume: bool = True) -> None:
    cfg = load_config(config_path)
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "promotion")
    wp_cfg = cfg["write_path"]
    run_type1_peeking_experiment(wp_cfg, out_dir)
    run_online_fdr_elond_experiment(wp_cfg, out_dir, resume=resume)
    run_elond_budget_sensitivity(wp_cfg, out_dir)
    run_cusum_drift_experiment(wp_cfg, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()
    main(args.config, resume=not args.no_resume)
