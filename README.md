# AURA-Reliability

Code, configurations, and frozen empirical results for **Selective Conformal Risk Control and Test Martingales for Reliable Semantic Caching and Skill Promotion in Language Model Agents**.

## Contents (`aura-reliability-experiments.zip`)

- `experiments/aura_reliability/`: Read-path selective LTT caching, 24-feature CPU stability gate, write-path 3-point mixture betting supermartingale, e-LOND online FDR, Holdout CUSUM, and serving profiler.
- `experiments/configs/default.yaml`: Unified configuration (`Qwen/Qwen2.5-7B-Instruct` 4-bit NF4, `BAAI/bge-reranker-base`, 20/80 split, 24-feature standardized L2 logistic stability gate).
- `experiments/scripts/`: Experiment runners and figure/table exporters.
- `experiments/results/`: Authoritative raw JSON/CSV results and publication vector PDFs (excluding legacy caches).
- `experiments/tests/`: Unit tests (`pytest`).

## Quick Start

```bash
unzip aura-reliability-experiments.zip
cd experiments
pip install -r requirements.txt
pytest tests/
```
