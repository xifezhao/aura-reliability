"""Generate publication-quality PDF figures & LaTeX table fragments strictly from results/ JSON/CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from aura_reliability.utils.io import ensure_dir, load_config, load_json


COLORS = {
    "ours": "#1565C0",
    "teal": "#00796B",
    "green": "#2E7D32",
    "orange": "#E65100",
    "red": "#C62828",
    "gray": "#546E7A",
}


def plot_fig2_calibration(res_dir: Path, fig_dir: Path) -> None:
    ds_path = res_dir / "caching" / "delta_sweep.csv"
    tr_path = res_dir / "caching" / "webarena_rsel_trials.csv"
    if not ds_path.exists():
        return
    df_ds = pd.read_csv(ds_path)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    # Panel (a)
    ax = axes[0]
    ax.plot([0, 0.20], [0, 0.20], "--", color="black", lw=1.2, label="Nominal Bound ($\\mathrm{Viol.} = \\delta_{\\mathrm{risk}}$)")
    ax.fill_between([0, 0.20], [0, 0], [0, 0.20], color="#E8F5E9", alpha=0.7)
    style_map = {
        "webarena": (COLORS["ours"], "-", "o", "Ours (WebArena)"),
        "agentbench": (COLORS["teal"], "--", "^", "Ours (AgentBench)"),
        "swebench_lite": (COLORS["green"], ":", "D", "Ours (SWE-bench Lite)"),
    }
    for bench, (col, ls, mk, lab) in style_map.items():
        sub = df_ds[df_ds["benchmark"] == bench].sort_values("delta_risk")
        if len(sub) > 0:
            ax.plot(sub["delta_risk"], sub["viol_prob"], color=col, ls=ls, marker=mk, ms=4.5, lw=1.5, label=lab)
    eps_label = float(df_ds["epsilon_risk"].iloc[0]) if "epsilon_risk" in df_ds.columns and len(df_ds) > 0 else 0.05
    ax.set_xlabel(r"Nominal Failure Bound $\delta_{\mathrm{risk}}$")
    ax.set_ylabel(r"Empirical Violation Rate $\widehat{\mathbb{P}}(\hat{R}_{\mathrm{sel}} > \epsilon_{\mathrm{risk}})$")
    ax.set_title(rf"(a) Violation Rate vs. $\delta_{{\mathrm{{risk}}}}$ ($\epsilon_{{\mathrm{{risk}}}}={eps_label:g}$)")
    ax.set_xlim(0, 0.21)
    ax.set_ylim(0, 0.25)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper left")

    # Panel (b)
    ax = axes[1]
    if tr_path.exists():
        df_tr = pd.read_csv(tr_path)
        for col_name, color, label in [
            ("ours_r_sel", COLORS["ours"], "Stability-Gated LTT (Ours)"),
            ("uncalibrated_r_sel", COLORS["orange"], "Uncalibrated Cross-Enc."),
            ("uncond_crc_r_sel", COLORS["red"], "Unconditional CRC"),
        ]:
            vals = df_tr[col_name].dropna().values
            if len(vals) > 0:
                ax.hist(vals, bins=20, density=True, alpha=0.35, color=color, edgecolor=color, label=label)
        ax.axvline(eps_label, color="black", ls="--", lw=1.3, label=rf"Target $\epsilon_{{\mathrm{{risk}}}}={eps_label:g}$")
    ax.set_xlabel(r"Empirical Selective Risk $\hat{R}_{\mathrm{sel}}$")
    ax.set_ylabel("Empirical Density")
    ax.set_title(r"(b) Distribution of $\hat{R}_{\mathrm{sel}}$ on WebArena")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_calibration_curves.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_pareto(res_dir: Path, fig_dir: Path) -> None:
    p_path = res_dir / "serving" / "pareto_ttft.csv"
    if not p_path.exists():
        return
    df = pd.read_csv(p_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for ax, bench, title in zip(axes, ["webarena", "agentbench"], ["(a) WebArena", "(b) AgentBench (DB/OS)"]):
        sub = df[df["benchmark"] == bench]
        for m, col, ls, mk, lab in [
            ("ours_full_plan", COLORS["green"], "-", "^", "Stability-Gated LTT + Full Plan (Ours)"),
            ("stability_gated_ltt_kv", COLORS["ours"], "-", "o", "Stability-Gated LTT + KV (Ours)"),
            ("uncond_crc", COLORS["red"], "--", "s", "Uncond. CRC"),
            ("gptcache", COLORS["orange"], ":", "D", "GPTCache"),
        ]:
            msub = sub[sub["method"] == m].sort_values("effective_ttft_ms", ascending=False)
            if len(msub) > 0:
                ax.plot(msub["effective_ttft_ms"], msub["task_accuracy_pct"], color=col, ls=ls, marker=mk, lw=1.6, label=lab)
        unc = sub[sub["method"] == "uncached_llm"]
        if len(unc) > 0:
            ax.scatter(unc["effective_ttft_ms"], unc["task_accuracy_pct"], color=COLORS["gray"], marker="*", s=120, zorder=5, label="Uncached LLM")
        ax.set_xlabel("Effective Median TTFT (ms)")
        ax.set_ylabel("Task Consensus Accuracy (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_pareto_ttft.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig4_peeking(res_dir: Path, fig_dir: Path) -> None:
    p_path = res_dir / "promotion" / "type1_peeking.csv"
    if not p_path.exists():
        return
    df = pd.read_csv(p_path)
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.axhspan(0, 5.0, color="#E8F5E9", alpha=0.8)
    ax.axhline(5.0, color="black", ls="--", lw=1.2, label=r"Nominal Bound $\alpha_{\mathrm{stat}} = 5.0\%$")
    ax.plot(df["horizon_S"], df["fixed_ttest_pct"], color=COLORS["red"], ls=":", marker="D", lw=1.5, label="Fixed-Sample $t$-Test (Peeked)")
    ax.plot(df["horizon_S"], df["beta_binomial_pct"], color=COLORS["orange"], ls="--", marker="s", lw=1.5, label="Ad-Hoc Beta-Binomial (Peeked)")
    ax.plot(df["horizon_S"], df["betting_supermartingale_pct"], color=COLORS["ours"], ls="-", marker="o", lw=1.8, label="Betting Supermartingale (Ours)")
    ax.set_xlabel("Horizon $S$ (Trial Pairs)")
    ax.set_ylabel("Cumulative Type-I Error Rate (%)")
    ax.set_title("Cumulative Type-I Error Under Continuous Peeking")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_type1_peeking.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig5_elond(res_dir: Path, fig_dir: Path) -> None:
    p_path = res_dir / "promotion" / "online_fdr_elond.csv"
    if not p_path.exists():
        return
    df = pd.read_csv(p_path)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    ax = axes[0]
    ax.axhspan(0, 0.05, color="#E8F5E9", alpha=0.8)
    ax.axhline(0.05, color="black", ls="--", lw=1.2, label=r"$\alpha_{\mathrm{stat}} = 0.05$")
    ax.plot(df["skill_index_t"], df["offline_bh_peeked_fdr_mean"], color=COLORS["red"], ls=":", marker="D", lw=1.4, label="Offline BH (Peeked)")
    ax.plot(df["skill_index_t"], df["unadj_martingale_fdr_mean"], color=COLORS["orange"], ls="--", marker="s", lw=1.4, label="Unadj. Martingale")
    ax.plot(df["skill_index_t"], df["elond_slow_fdr_mean"], color=COLORS["ours"], ls="-", marker="o", lw=1.7, label="e-LOND (Slow Decay)")
    ax.plot(df["skill_index_t"], df["elond_quadratic_fdr_mean"], color=COLORS["teal"], ls="-.", marker="^", lw=1.5, label=r"e-LOND ($6/\pi^2 t^2$)")
    ax.set_xlabel("Skill Index $t$")
    ax.set_ylabel("Empirical Online FDR")
    ax.set_title("(a) Online FDR (80% Null Stream)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.5)

    ax = axes[1]
    ax.plot(df["skill_index_t"], df["oracle_bh_td_mean"], color=COLORS["gray"], ls=":", lw=1.4, label="Oracle Offline BH")
    ax.plot(df["skill_index_t"], df["elond_slow_td_mean"], color=COLORS["ours"], ls="-", marker="o", lw=1.7, label="e-LOND (Slow Decay)")
    ax.plot(df["skill_index_t"], df["elond_quadratic_td_mean"], color=COLORS["teal"], ls="-.", marker="^", lw=1.5, label=r"e-LOND ($6/\pi^2 t^2$)")
    ax.set_xlabel("Skill Index $t$")
    ax.set_ylabel("Cumulative True Discoveries")
    ax.set_title("(b) Cumulative True Discoveries")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_online_fdr_elond.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_v6_3panel(res_dir: Path, fig_dir: Path) -> None:
    """Expanded 3-panel Fig. 2: (a) Viol vs delta, (b) Certified Hit% vs delta, (c) 1,000-trial R_sel distribution."""
    sum_path = res_dir / "read_path" / "selective_caching_summary.json"
    tri_path = res_dir / "read_path" / "rsel_trials_eps05.csv"
    if not (sum_path.exists() and tri_path.exists()):
        return
    from matplotlib.patches import Patch

    rc_sum = load_json(sum_path)
    drows = rc_sum["delta_sweep_rows"]
    df_t = pd.read_csv(tri_path)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.8, 3.25), constrained_layout=True)
    ax1.plot([0, 0.21], [0, 0.21], "k--", lw=1.2, label=r"Bound ($\mathrm{Viol.}=\delta_{\mathrm{risk}}$)")
    styles = {
        ("webarena", "05"): ("#1f77b4", "o-", r"WebArena ($\epsilon=0.05$)"),
        ("webarena", "10"): ("#1f77b4", "s--", r"WebArena ($\epsilon=0.10$)"),
        ("agentbench", "05"): ("#d62728", "^-", r"AgentBench ($\epsilon=0.05$)"),
        ("agentbench", "10"): ("#d62728", "D--", r"AgentBench ($\epsilon=0.10$)"),
        ("swebench_lite", "05"): ("#2ca02c", "v:", r"SWE-bench (fail-closed)"),
    }
    for (b, ek), (col, fmt, lbl) in styles.items():
        sub = sorted([r for r in drows if r["benchmark"] == b], key=lambda x: x["delta_risk"])
        xs = [r["delta_risk"] for r in sub]
        ax1.plot(xs, [r[f"viol_rate_eps{ek}"] for r in sub], fmt, color=col, lw=1.6, ms=4.3, label=lbl)
        if b != "swebench_lite":
            ax2.plot(xs, [r[f"hit_eps{ek}"] for r in sub], fmt, color=col, lw=1.6, ms=4.3, label=lbl)

    ax1.set_xlabel(r"Nominal failure probability $\delta_{\mathrm{risk}}$")
    ax1.set_ylabel(r"Empirical violation $\mathbb{P}(R_{\mathrm{sel}} > \epsilon_{\mathrm{risk}})$")
    ax1.set_title("(a) Finite-Sample Risk Violation")
    ax1.set_xlim(0.0, 0.21)
    ax1.set_ylim(-0.005, 0.215)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper left", fontsize=6.9)

    ax2.set_xlabel(r"Nominal failure probability $\delta_{\mathrm{risk}}$")
    ax2.set_ylabel("Certified overall hit rate (%)")
    ax2.set_title(r"(b) Certified Hit Rate vs. $\delta_{\mathrm{risk}}$")
    ax2.set_xlim(0.0, 0.21)
    ax2.set_ylim(-2, 82)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="center right", fontsize=7.0)

    wa = df_t[df_t["benchmark"] == "webarena"]
    ab = df_t[df_t["benchmark"] == "agentbench"]
    positions = [1.0, 1.8, 2.6, 4.0, 4.8, 5.6]
    box_vals = [
        wa["ours_r_sel"].to_numpy(), wa["uncond_crc_r_sel"].to_numpy(), wa["gptcache_r_sel"].to_numpy(),
        ab["ours_r_sel"].to_numpy(), ab["uncond_crc_r_sel"].to_numpy(), ab["gptcache_r_sel"].to_numpy(),
    ]
    box_cols = ["#1f77b4", "#ff7f0e", "#d62728", "#1f77b4", "#ff7f0e", "#d62728"]
    bp = ax3.boxplot(box_vals, positions=positions, widths=0.58, patch_artist=True, showfliers=False,
                     medianprops=dict(color="black", lw=1.4))
    for patch, col in zip(bp["boxes"], box_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.72)
    ax3.axhline(0.05, color="#b22222", ls="--", lw=1.4)
    handles = [
        Patch(facecolor="#1f77b4", alpha=0.72, edgecolor="black", label="Ours (LTT)"),
        Patch(facecolor="#ff7f0e", alpha=0.72, edgecolor="black", label="Uncond. CRC"),
        Patch(facecolor="#d62728", alpha=0.72, edgecolor="black", label="GPTCache"),
        plt.Line2D([0], [0], color="#b22222", ls="--", lw=1.4, label=r"Ceiling $\epsilon=0.05$"),
    ]
    ax3.set_xticks([1.8, 4.8])
    ax3.set_xticklabels(["WebArena", "AgentBench"])
    ax3.set_ylabel(r"Empirical selective risk $\hat{R}_{\mathrm{sel}}$")
    ax3.set_title(r"(c) 1,000-Resplit $\hat{R}_{\mathrm{sel}}$ ($\epsilon=0.05$)")
    ax3.set_ylim(-0.005, 0.145)
    ax3.grid(alpha=0.25)
    ax3.legend(handles=handles, loc="upper left", fontsize=6.9, ncol=2)

    fig.savefig(fig_dir / "fig2_read_path_calibration.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_fig6_cusum_drift(res_dir: Path, fig_dir: Path) -> None:
    """Fig. 6: Holdout CUSUM drift detection (Panel a: 500-rep MC FA & delay; Panel b: real 7B AgentBench holdout)."""
    cus_path = res_dir / "promotion" / "cusum_drift.json"
    real_path = res_dir / "promotion" / "real_llm_skill_promotion.json"
    if not (cus_path.exists() and real_path.exists()):
        return
    cus = load_json(cus_path)
    rcus = load_json(real_path)["real_cusum"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.3), constrained_layout=True)
    x_cats = np.arange(2)
    fa_vals = [cus["lcb_anchored"]["stationary_false_alarm_rate_pct"], cus["mean_anchored"]["stationary_false_alarm_rate_pct"]]
    del_means = [cus["lcb_anchored"]["detection_delay"]["mean"], cus["mean_anchored"]["detection_delay"]["mean"]]
    del_ci95 = [cus["lcb_anchored"]["detection_delay"]["ci95"], cus["mean_anchored"]["detection_delay"]["ci95"]]
    del_meds = [cus["lcb_anchored"]["detection_delay"]["median"], cus["mean_anchored"]["detection_delay"]["median"]]
    del_p95 = [cus["lcb_anchored"]["detection_delay"]["p95"], cus["mean_anchored"]["detection_delay"]["p95"]]

    w = 0.32
    ax1.bar(x_cats - w / 2, fa_vals, w, color=["#1f77b4", "#d62728"], alpha=0.85, label="Stationary FA (%)")
    for xi, fv in zip(x_cats - w / 2, fa_vals):
        ax1.text(xi, fv + 1.8, f"{fv:.2f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_ylabel("Stationary false-alarm rate (%)")
    ax1.set_ylim(0, 74)
    ax1.set_xticks(x_cats)
    ax1.set_xticklabels(["LCB-Anchored\n(Ours)", "Mean-Anchored\n(Winner's Curse)"])

    ax1r = ax1.twinx()
    ax1r.bar(x_cats + w / 2, del_means, w, yerr=del_ci95, capsize=3.5, color=["#aec7e8", "#ff9896"],
             edgecolor=["#1f77b4", "#d62728"], lw=1.1, label="Mean Delay (±95% CI)")
    ax1r.scatter(x_cats + w / 2, del_meds, color="black", marker="D", s=26, zorder=5, label="Median Delay")
    ax1r.scatter(x_cats + w / 2, del_p95, color="#2ca02c", marker="^", s=30, zorder=5, label="P95 Delay")
    ax1r.set_ylabel("Post-drift detection delay (pairs)")
    ax1r.set_ylim(0, 455)
    ax1.set_title(r"(a) Holdout CUSUM ($500$ Reps, $h=25.59$, $\mathrm{ARL}_0=5{,}000$)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1r.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper center", fontsize=6.8, ncol=2)

    cats_b = ["Stationary Traffic\n(80 unseen tasks,\nuplift $+0.913$)", "Schema-v2 Drift\n(80 unseen tasks,\nuplift $-0.663$)"]
    max_s = [rcus["stationary_max_S"], rcus["drift_max_S"]]
    ax2.bar([0, 1], max_s, width=0.46, color=["#1f77b4", "#d62728"], alpha=0.85, edgecolor="black", lw=0.8)
    ax2.axhline(rcus["h_alarm"], color="black", ls="--", lw=1.4, label=rf"Alarm threshold $h = {rcus['h_alarm']:.1f}$")
    ax2.text(0, max_s[0] + 0.18, f"max $C_r = {max_s[0]:.2f}$\n(0 alarms)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.text(1, max_s[1] + 0.18, f"max $C_r = {max_s[1]:.2f}$\n(Alarm at pair #{rcus['drift_alarm_step']}!)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(cats_b)
    ax2.set_ylabel(r"Peak CUSUM statistic $\max_{r} C_r$")
    ax2.set_ylim(0, 6.4)
    ax2.set_title(r"(b) Real 7B AgentBench Holdout ($\mathrm{LCB}=0.265$)")
    ax2.legend(loc="upper left", fontsize=7.8)

    fig.savefig(fig_dir / "fig6_cusum_drift.pdf", bbox_inches="tight")
    plt.close(fig)


def export_latex_tables(res_dir: Path, tab_dir: Path) -> None:
    # Table 3: Betting Ablation
    bet_path = res_dir / "ablations" / "betting_ablation.csv"
    if bet_path.exists():
        df = pd.read_csv(bet_path)
        lines = ["% Auto-generated from results/ablations/betting_ablation.csv"]
        for _, r in df.iterrows():
            med_m = f"{r['moderate_med_tau']:.0f}" if np.isfinite(r["moderate_med_tau"]) else "--"
            med_s = f"{r['strong_med_tau']:.0f}" if np.isfinite(r["strong_med_tau"]) else "--"
            lines.append(
                f"{r['strategy']} & {r['null_type1_err']:.3f} & {r['moderate_power_pct']:.1f} & {med_m} & {r['strong_power_pct']:.1f} & {med_s} \\\\"
            )
        (tab_dir / "tab3_ablation_betting.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Table 4: Sample Complexity
    sc_path = res_dir / "theory" / "sample_complexity.json"
    if sc_path.exists():
        data = load_json(sc_path)
        lines = ["% Auto-generated from results/theory/sample_complexity.json"]
        for r in data["table4_rows"]:
            lines.append(f"${r['epsilon_risk']}$ & {r['exact_d005']} & {r['closed_d005']} & {r['exact_d001']} & {r['closed_d001']} \\\\")
        (tab_dir / "tab4_sample_complexity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Serving Breakdown & Multi-Context Speedup Table (Sec. 7.3)
    cp_path = res_dir / "serving" / "control_plane_latency.json"
    pt_path = res_dir / "serving" / "pareto_ttft.json"
    if cp_path.exists() and pt_path.exists():
        cp = load_json(cp_path)
        pt = load_json(pt_path)
        profs = pt["context_profiles"]
        rows = pt["rows"]
        lines = ["% Auto-generated from results/serving/{control_plane_latency,pareto_ttft}.json"]
        for b, lbl in [("webarena", "WebArena"), ("agentbench", "AgentBench (DB/OS)"), ("swebench_lite", "SWE-bench Lite")]:
            c = cp[b]
            lines.append(
                f"{lbl} & {c['gate_cpu_ms']:.2f} & {c['retrieval_filter_median_ms']:.2f} & "
                f"{c['cross_encoder_fp16_gpu_ms']:.2f} & {c['total_control_plane_median_ms']:.2f} \\\\"
            )
        lines.append("% Multi-context scaling (WebArena, eps=0.10):")
        cp_wa = cp["webarena"]["total_control_plane_median_ms"]
        for ctx in ("512", "2048", "4096"):
            pr = profs[ctx]
            r10 = [r for r in rows if r["benchmark"] == "webarena" and r["context_tokens"] == int(ctx) and r["method"] == "ours_full_plan" and abs(r["param"] - 0.10) < 1e-6][0]
            cp_pct = 100.0 * cp_wa / pr["uncached_ttft_median_ms"]
            lines.append(
                f"{int(ctx):,} & {pr['uncached_ttft_median_ms']:.1f} & {pr['kv_cached_ttft_median_ms']:.1f} & "
                f"{pr['full_gen_median_ms']:.1f} & {cp_pct:.2f}\\% & {r10['ttft_speedup']:.2f}$\\times$ & {r10['e2e_speedup']:.2f}$\\times$ \\\\"
            )
        (tab_dir / "tab_serving_breakdown.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Appendix C: Stability Gate Diagnostics Table
    gd_path = res_dir / "read_path" / "stability_gate_diagnostics.json"
    if gd_path.exists():
        gd = load_json(gd_path)
        lines = ["% Auto-generated from results/read_path/stability_gate_diagnostics.json"]
        for b, lbl in [("webarena", "WebArena"), ("agentbench", "AgentBench (DB/OS)"), ("swebench_lite", "SWE-bench Lite")]:
            g = gd[b]
            lines.append(
                f"{lbl} & {g['n_train']} & {g['n_cal_test']} & {100.0 * g['stable_rate_test']:.1f}\\% & "
                f"{g['auroc']:.3f} & {g['precision']:.3f} & {g['recall']:.3f} & {100.0 * g['admission_rate']:.1f}\\% & "
                f"{g['gamma_gate']:.2f} & {g['median_cpu_latency_ms']:.2f} & {g['reranker_auc']:.3f} \\\\"
            )
        (tab_dir / "tab_gate_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    res_dir = Path(cfg["output_dir"])
    fig_dir = ensure_dir(res_dir / "figures")
    tab_dir = ensure_dir(res_dir / "tables")

    plot_fig2_v6_3panel(res_dir, fig_dir)
    plot_fig3_pareto(res_dir, fig_dir)
    plot_fig4_peeking(res_dir, fig_dir)
    plot_fig5_elond(res_dir, fig_dir)
    plot_fig6_cusum_drift(res_dir, fig_dir)
    export_latex_tables(res_dir, tab_dir)
    print(f"[plot_and_export] Generated figures -> {fig_dir} and tables -> {tab_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
