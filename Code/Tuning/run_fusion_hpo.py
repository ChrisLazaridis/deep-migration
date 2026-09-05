"""Canonical provider-only paired-condition Fusion HPO CLI."""
from __future__ import annotations

import argparse

from Scientific_Protocol.methodology_artifacts import methodology_json_dumps
from Training.methodology_device import resolve_device
from Training.providers import OECDCutoffProvider
from Tuning.canonical_hpo import (
    configured_experiment_config,
    frozen_experiment_config,
    run_canonical_hpo,
    validate_frozen_config,
    validate_fusion_provider_payloads,
    validation_summary,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run configuration-driven paired-condition Fusion HPO.")
    parser.add_argument("action", choices=("validate", "dry-run", "run"))
    parser.add_argument("--config", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = configured_experiment_config(args.config) if args.config else frozen_experiment_config()
    validate_frozen_config(config, family="fusion")
    device = resolve_device(config.device)
    provider = OECDCutoffProvider(config.data_root)
    validate_fusion_provider_payloads(config, provider=provider)
    if args.action in {"validate", "dry-run"}:
        summary = validation_summary(config, family="fusion", device=device)
        summary["conditions"] = ["rolling", "rf_distill"]
        print(methodology_json_dumps(summary))
        return 0
    print(methodology_json_dumps(
        run_canonical_hpo(config, family="fusion", provider=provider, device=device),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
