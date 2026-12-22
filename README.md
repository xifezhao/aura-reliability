# AURA-Reliability

Code, configurations, unit tests, and frozen empirical results for **Selective Conformal Risk Control and Test Martingales for Reliable Semantic Caching and Skill Promotion in Language Model Agents**.

## Repository Layout

- `aura_reliability/`: Core library (read-path selective LTT caching, 24-feature CPU stability gate, write-path 3-point mixture betting supermartingale, e-LOND online FDR, Holdout CUSUM, serving profiler).
- `configs/`: Unified YAML configurations (`default.yaml` for v6 7B NF4 + `bge-reranker-base` + 24-feature L2 logistic gate; `smoke.yaml` for fast smoke tests).
- `scripts/`: Experiment runners and figure/table exporters.
- `colab/`: Colab GPU notebook and v6 runner script.
- `results/`: Authoritative raw JSON/CSV results, LaTeX tables, and publication vector PDFs.
- `tests/`: Unit test suite (`pytest`).

## Quick Start

```bash
pip install -r requirements.txt
pytest tests/
```
