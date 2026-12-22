# AURA-Reliability: Selective Conformal Risk Control & Test Martingales for LLM Agent Memory

Official codebase, unified configurations, unit tests, and frozen empirical artifacts for:

> **Selective Conformal Risk Control and Test Martingales for Reliable Semantic Caching and Skill Promotion in Language Model Agents**

---

## Overview

Autonomous LLM agents rely on two memory mechanisms to amortize long-context serving cost and retain operational knowledge across sessions:
1. **Online Read Path (Semantic Caching)**: Existing static cosine cutoffs (e.g., GPTCache) and marginal Conformal Risk Control (CRC) fail to bound the *conditional (selective) false-hit rate* $\Pr(\text{Error} \mid \text{Hit})$. **AURA-Reliability** introduces a sub-millisecond ($0.42\text{--}0.50\,\mathrm{ms}$) 24-feature CPU stability gate $g_\psi(q)$, deterministic hard-invariant filtering, and Learn-then-Test (LTT) calibration with exact lower-tail Binomial $p$-values and Fixed Sequence Testing—guaranteeing finite-sample selective risk control $\mathbb{P}(R_{\mathrm{sel}}(\hat{\lambda}_{\mathrm{sel}}) > \epsilon_{\mathrm{risk}}) \le \delta_{\mathrm{risk}}$ without Bonferroni penalties or loss monotonicity, plus multi-turn trajectory error-induction bounds.
2. **Asynchronous Write Path (Dynamic Skill Promotion)**: Continuous monitoring of candidate skills with fixed-sample tests inflates Type-I error via optional stopping (*peeking*) and inflates online FDR across streams. **AURA-Reliability** formulates skill promotion as paired online A/B testing over bounded payoff differences $Z_s \in [-1, 1]$, combining an $\mathcal{O}(1)$-memory ($40\,\mathrm{B}$/skill) parameter-free **3-point Mixture Betting Supermartingale** ($\lambda_k \in \{0.10, 0.22, 0.40\}$), **e-LOND** online FDR control under arbitrary cross-skill dependence ($\mathrm{FDR} \le \alpha_{\mathrm{stat}}$), and **LCB-anchored Holdout CUSUM** drift detection ($2\%$ persistent holdout) to eliminate winner's-curse false alarms.

---

## Repository Structure

```text
.
├── README.md
├── requirements.txt
├── configs/
│   ├── default.yaml                  # Full v6 configuration (Qwen2.5-7B-Instruct NF4, bge-reranker-base, 24-feat L2 gate)
│   └── smoke.yaml                    # Fast local CPU smoke-test configuration
├── aura_reliability/
│   ├── data/
│   │   ├── loaders.py                # WebArena, AgentBench (DB/OS), and SWE-bench Lite 1-to-1 deduplicated loaders
│   │   ├── preprocessing.py          # Strict base-task group splitting & zero-leakage hygiene
│   │   └── rollout_collector.py      # m=5 consensus rollout collection & canonical equivalence evaluation
│   ├── read_path/
│   │   ├── stability_gate.py         # 24-feature CPU stability gate (standardized L2 Logistic Regression, C=1.0)
│   │   ├── retrieval.py              # Dense bge-large-en-v1.5 retrieval + deterministic hard invariant filters
│   │   ├── cross_encoder.py          # Frozen FP16 bge-reranker-base + 5-fold OOF logistic calibration head
│   │   ├── selective_ltt.py          # Exact lower-tail Binomial LTT + Fixed Sequence Testing (Algorithm 1)
│   │   └── baselines.py              # GPTCache, Uncalibrated Cross-Encoder, and Unconditional CRC
│   ├── write_path/
│   │   ├── betting_martingale.py     # O(1)-memory 3-pt/5-pt Mixture, Plug-In, GRAPA, Damped ONS, Fixed-lambda
│   │   ├── elond.py                  # e-LOND online FDR controller (quadratic & slow-decay beta_t)
│   │   ├── cusum.py                  # LCB-anchored Holdout CUSUM + ARL_0 calibration
│   │   └── baselines.py              # Peeked t-test, Peeked Beta-Binomial, Peeked Offline BH, Oracle BH
│   ├── serving/
│   │   └── profiler.py               # Multi-turn (512 / 2,048 / 4,096 tok) TTFT, KV-prefix, and E2E profiler
│   └── utils/
│       ├── audit.py                  # SHA-256 cryptographic hash-chain audit logger
│       ├── io.py                     # Deterministic JSON/CSV/YAML I/O helpers
│       └── seed.py                   # Global RNG seeding (Python / NumPy / PyTorch)
├── scripts/
│   ├── run_all.py                    # End-to-end experiment entrypoint
│   ├── run_selective_caching.py      # Read-path calibration, delta sweeps, and N_cal scaling
│   ├── run_serving_latency.py        # Control-plane & multi-turn serving Pareto profiling
│   ├── run_write_path.py             # Peeking Type-I, e-LOND online FDR, budget/null stress, CUSUM
│   ├── run_ablations.py              # Stability-gate & betting-schedule ablations
│   ├── verify_theory_tables.py       # Exact Binomial & KL sample-complexity verification
│   └── plot_and_export.py            # Regenerate publication PDFs & LaTeX table fragments from results/
├── colab/
│   ├── run_colab_experiments.ipynb   # Google Colab GPU notebook entrypoint
│   └── run_colab_tmlr_v6.py          # Full v6 Tesla T4 GPU pipeline (7B NF4 rollouts + real 8-SOP loop)
├── tests/
│   ├── test_selective_ltt.py         # Unit tests for Binomial p-values, FST, and fail-closed boundaries
│   ├── test_betting_elond.py         # Unit tests for supermartingale validity, Ville bound, and e-LOND
│   ├── test_cusum_and_gate.py        # Unit tests for LCB-anchored CUSUM and 24-feature stability gate
│   └── test_data_hygiene.py          # Unit tests enforcing zero leakage & 1-to-1 group independence
└── results/                          # Frozen authoritative raw JSON/CSV artifacts, LaTeX tables, and PDFs
    ├── read_path/
    ├── serving/
    ├── promotion/
    ├── ablations/
    ├── theory/
    ├── tables/
    └── figures/
```

---

## Environment & Installation

- **GPU Environment (Full 7B Experiments)**: Single NVIDIA Tesla T4 (15.36 GB VRAM, CUDA 13.0), `Qwen/Qwen2.5-7B-Instruct` in 4-bit NF4 (`bitsandbytes`), `BAAI/bge-large-en-v1.5`, and frozen FP16 `BAAI/bge-reranker-base`.
- **CPU Environment (Unit Tests, Write-Path Simulations, Offline Plot Regeneration)**: Python 3.10+ with `numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `pyyaml`, `pytest`.

```bash
pip install -r requirements.txt
pytest tests/
```

---

## Reproducing Experiments

### 1. Fast Local Smoke Test & Unit Verification (CPU, <1 min)
```bash
pytest tests/ -v
python scripts/verify_theory_tables.py --config configs/smoke.yaml
```

### 2. Full GPU Pipeline (Google Colab Tesla T4)
Open `colab/run_colab_experiments.ipynb` on a T4 GPU runtime (or run `python colab/run_colab_tmlr_v6.py`) to execute:
- $m = 5$ stochastic rollouts ($T = 0.20, \texttt{top\_p} = 0.95$) of `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4) across all deduplicated tasks in **WebArena** ($798$), **AgentBench DB/OS** ($733$), and **SWE-bench Lite** ($300$);
- 1,000-resplit selective LTT calibration, $\delta_{\mathrm{risk}} \in [0.01, 0.20]$ sweeps, and $N_{\mathrm{cal}} \in [60, 350]$ scaling;
- Multi-turn ($512 / 2{,}048 / 4{,}096$-token) Full-Plan & KV-Prefix serving profiling;
- End-to-end real-LLM AgentBench 8-SOP sequential promotion ($160$ paired tasks) and unseen $80$-task Holdout CUSUM `schema_v2` drift verification.

### 3. Write-Path Simulations & Offline Figure/Table Export (CPU)
```bash
python scripts/run_write_path.py --config configs/default.yaml
python scripts/run_ablations.py --config configs/default.yaml
python scripts/plot_and_export.py --config configs/default.yaml
```

---

## Zero-Leakage & Split Hygiene Protocol

- **Strict 1-to-1 Task Independence**: Every unique base task (`group_id`) contributes at most one incoming query, eliminating intra-task paraphrase autocorrelation in $\mathcal{D}_{\mathrm{cal}}$.
- **Disjoint Partitioning**: $20\%$ $\mathcal{D}_{\mathrm{train}}$ (exclusively fits the 5-fold OOF cross-encoder calibration head, the 24-feature CPU stability gate $g_\psi$, and the fixed $\epsilon$-independent grid $\Lambda$) vs. $80\%$ held-out $\mathcal{D}_{\mathrm{cal}} \cup \mathcal{D}_{\mathrm{test}}$ evaluated over $1{,}000$ independent $60\% / 40\%$ Monte Carlo resplits.
- **Deterministic Seeding**: Training/primary splits use seed `42`; 1,000-resplit calibration & Type-I null trials use seeds `0..999`; 200-replicate e-LOND streams use seeds `0..199`.

---

## Headline Empirical Results (Frozen in `results/`)

| Component / Benchmark | Metric | Baseline | **AURA-Reliability (Ours)** | Source Artifact |
|---|---|---|---|---|
| **Read Path (12 Regimes, $\delta{=}0.05$)** | Risk-Valid Regimes ($\mathrm{Viol.}\le 0.05$) | 1/12 (GPTCache) – 2/12 (Uncond. CRC) | **12/12 ($\mathrm{Viol.}=0.000$)** | `results/read_path/table1_read_path.csv` |
| **WebArena / AgentBench ($\epsilon{=}0.10$)** | Certified Overall Hit Rate (Gate AUROC) | Uncertified / Ungated AB: 38.4% | **72.5% / 55.0%** (+16.5 pp AB; AUROC 0.754 / 0.772) | `results/read_path/table1_read_path.csv`, `stability_gate_diagnostics.json` |
| **SWE-bench Lite ($\epsilon\le 0.10$)** | Fail-Closed Safety (Gate AUROC) | 100% Viol. (Uncond. CRC / GPTCache) | **0.0% hits, $\mathrm{Viol.}=0.000$** (AUROC 0.676; $< n_{\min}^{(0)}$) | `results/read_path/table1_read_path.csv` |
| **Tesla T4 Serving ($2\mathrm{k}\text{--}4\mathrm{k}$ tok)** | Control Plane / Net TTFT & E2E Speedup | GPTCache acc drops to 92.26% / 91.74% | **9.11–9.37 ms CP**; **2.73×–3.66×** ($\epsilon\in[.08,.10]$), up to **3.68× WA / 3.96× AB** ($\epsilon{=}0.12$) | `results/serving/pareto_ttft.csv`, `control_plane_latency.json` |
| **Continuous Peeking ($S{=}500$)** | Cumulative Type-I Error ($\alpha{=}0.05$) | 33.70% ($t$-test) / 34.70% (Beta-Binom.) | **3.10%** (3-pt Mixture, 40 B/skill) | `results/promotion/type1_peeking.csv` |
| **Online FDR ($T{=}2{,}000$, $\pi_0{=}0.80$)** | $\widehat{\mathrm{FDR}}$ / $\mathrm{FDX}_{0.05}$ / Recall ($S_{\max}{=}2\mathrm{k}$) | 0.256 FDR / 100% $\mathrm{FDX}_{0.05}$ (Peeked BH) | **$\le 0.0004$ FDR / 2.0% $\mathrm{FDX}_{0.05}$ / 84.1% Recall** | `results/promotion/online_fdr_elond.csv`, `elond_fdx_summary.csv` |
| **Holdout CUSUM ($h{=}25.59$)** | Stationary FA / 400-Pair Det. ($\Delta_{\mathrm{post}}{=}-.05$) | 60.34% FA / 100% Det. (Mean-Anchored) | **0.00% FA / 46.9% (168/358)**; **89–100%** for $\Delta_{\mathrm{post}}\le -0.10$ | `results/promotion/cusum_drift.json`, `cusum_drift_sensitivity.csv` |
| **Real 7B AgentBench 8-SOP Loop** | True Promotions / False / Drift Alarm | — | **4/4 Promoted ($\bar{\tau}{=}29.5$, 81.6% saved), 0 False, Pair #5 Alarm** | `results/promotion/real_llm_skill_promotion.json` |

---

## Paper-to-Artifact Traceability

| Paper Item | Description | Authoritative Data & Figure File(s) |
|---|---|---|
| **Table 1 / Fig. 2 / Fig. 7** | Selective calibration, $\delta_{\mathrm{risk}}$ sweeps, $\hat{R}_{\mathrm{sel}}$ violins, $N_{\mathrm{cal}}$ scaling, dual $\mathrm{Viol.}/\mathrm{V}_{\mathrm{t}}$ | `results/read_path/{table1_read_path,delta_sweep,delta_sweep_enriched,rsel_trials_eps05,cal_size_scaling}.csv`, `results/figures/{fig2_read_path_calibration,fig_app_viol_dual}.pdf` |
| **Table 2 / Fig. 3 / Fig. 8** | Control-plane breakdown, 512–4,096 tok scaling, Full-Plan vs. KV-Prefix & Uncond. CRC Pareto | `results/serving/{control_plane_latency,llm_ttft_long_context,uncond_crc_pareto_2048}.json`, `pareto_ttft.csv`, `results/figures/{fig3_pareto_ttft,fig_app_kv_vs_full}.pdf` |
| **Table 3 / Fig. 4 / Fig. 6(d)** | Peeking Type-I, wealth trajectories, 8-strategy betting ablation, real 7B 8-SOP loop | `results/promotion/{type1_peeking.csv,real_llm_skill_promotion.json}`, `results/ablations/betting_ablation_enriched.csv`, `results/figures/fig4_type1_peeking.pdf` |
| **Fig. 5 / Fig. 9** | e-LOND online FDR, Power–Budget sensitivity, null-proportion stress, 200-rep FDP & $\mathrm{FDX}_{0.05}$ | `results/promotion/{online_fdr_elond,elond_budget_sensitivity,elond_null_proportion_stress,elond_fdx_summary}.csv`, `online_fdr_elond_ckpt.json`, `results/figures/{fig5_online_fdr_elond,fig_app_fdp_dist}.pdf` |
| **Fig. 6(a–c)** | Holdout CUSUM winner's-curse elimination, trajectory dynamics, drift-severity sweep | `results/promotion/{cusum_drift.json,cusum_drift_sensitivity.csv}`, `results/figures/fig6_cusum_drift.pdf` |
| **Table 4 / Table 6–7** | Read-path gating ablation & 24-feature CPU gate diagnostics | `results/ablations/gating_ablation.csv`, `results/read_path/stability_gate_diagnostics.json` |
| **Table 5 / Table 9** | Exact Binomial/KL sample complexity & 8-strategy betting ablation table | `results/theory/sample_complexity.json`, `results/ablations/betting_ablation_enriched.csv` |
