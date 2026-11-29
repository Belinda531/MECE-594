"""Command line entry point: ``python -m olist_pipeline``."""

from __future__ import annotations

import argparse
import logging

from .config import load_config
from .pipeline import run_pipeline


def main(argv: list[str] | None = None) -> None:
    """Parse arguments and run the pipeline."""
    parser = argparse.ArgumentParser(description="Build the processed Olist satisfaction dataset.")
    parser.add_argument("--config", default=None, help="YAML config (default: config/config.yaml)")
    parser.add_argument("--raw-dir", default=None, help="Folder with the raw Olist CSVs")
    parser.add_argument("--out-dir", default=None, help="Folder for processed parquet files")
    parser.add_argument(
        "--drop-sensitive-proxies",
        action="store_true",
        help="Exclude location-proxy columns from the model-ready matrices",
    )
    parser.add_argument(
        "--skip-leakage-check",
        action="store_true",
        help="Skip the history-causality check (not recommended)",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cfg = load_config(args.config)
    run_pipeline(
        cfg,
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        drop_sensitive_proxies=args.drop_sensitive_proxies,
        skip_leakage_check=args.skip_leakage_check,
    )


if __name__ == "__main__":
    main()
