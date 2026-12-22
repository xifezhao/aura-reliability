"""Verify Appendix B Table 4 (exact zero-error hit complexity) and Proposition B.2 N_min."""

from __future__ import annotations

import argparse
from pathlib import Path

from aura_reliability.read_path.selective_ltt import (
    closed_form_zero_error_nmin,
    exact_zero_error_nmin,
    total_gated_budget_Nmin,
)
from aura_reliability.utils.io import ensure_dir, load_config, save_csv, save_json


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    out_dir = ensure_dir(Path(cfg["output_dir"]) / "theory")

    eps_list = [0.05, 0.02, 0.01, 0.005]
    delta_list = [0.05, 0.01]
    rows = []
    for eps in eps_list:
        row = {"epsilon_risk": eps}
        for delta in delta_list:
            tag = str(delta).replace(".", "")
            row[f"exact_d{tag}"] = exact_zero_error_nmin(eps, delta)
            row[f"closed_d{tag}"] = closed_form_zero_error_nmin(eps, delta)
        rows.append(row)

    example_Nmin = total_gated_budget_Nmin(
        n_req=exact_zero_error_nmin(0.01, 0.05),
        p_hit=0.35,
        eta=0.05,
    )

    payload = {
        "table4_rows": rows,
        "prop_b2_example": {
            "epsilon_risk": 0.01,
            "delta_risk": 0.05,
            "n_req": exact_zero_error_nmin(0.01, 0.05),
            "p_hit": 0.35,
            "eta": 0.05,
            "N_min": example_Nmin,
        },
    }
    save_json(payload, out_dir / "sample_complexity.json")
    save_csv(rows, out_dir / "sample_complexity.csv")
    print(f"[verify_theory_tables] Saved {len(rows)} rows; Prop B.2 example N_min = {example_Nmin}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()
    main(args.config)
