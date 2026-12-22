"""One-click reproducible entrypoint for all AURA-Reliability experiments."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure experiments/ is on sys.path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import (
    plot_and_export,
    run_ablations,
    run_selective_caching,
    run_serving_latency,
    run_write_path,
    verify_theory_tables,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AURA-Reliability full or smoke experiment suite.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config file.")
    parser.add_argument("--no-resume", action="store_true", help="Disable checkpoint resume.")
    parser.add_argument(
        "--stage",
        choices=["all", "theory", "write_path", "caching", "ablations", "serving", "plot"],
        default="all",
    )
    args = parser.parse_args()
    resume = not args.no_resume

    if args.stage in ("all", "theory"):
        verify_theory_tables.main(args.config)
    if args.stage in ("all", "write_path"):
        run_write_path.main(args.config, resume=resume)
    if args.stage in ("all", "caching"):
        run_selective_caching.main(args.config)
    if args.stage in ("all", "ablations"):
        run_ablations.main(args.config)
    if args.stage in ("all", "serving"):
        run_serving_latency.main(args.config)
    if args.stage in ("all", "plot"):
        plot_and_export.main(args.config)


if __name__ == "__main__":
    main()
