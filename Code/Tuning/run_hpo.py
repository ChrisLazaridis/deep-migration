"""Canonical provider-only HPO CLI for non-Fusion model families."""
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
    validate_provider_payloads,
    validation_summary,
)
from Tuning.families import HPO_FAMILIES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run configuration-driven canonical HPO.")
    parser.add_argument("family", choices=tuple(family for family in HPO_FAMILIES if family != "fusion"))
    parser.add_argument("action", choices=("validate", "dry-run", "run"))
    parser.add_argument("--config", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = configured_experiment_config(args.config) if args.config else frozen_experiment_config()
    validate_frozen_config(config, family=args.family)
    device = resolve_device(config.device)
    provider = OECDCutoffProvider(config.data_root)
    validate_provider_payloads(config, family=args.family, provider=provider)
    if args.action in {"validate", "dry-run"}:
        print(methodology_json_dumps(
            validation_summary(config, family=args.family, device=device),
        ))
        return 0
    print(methodology_json_dumps(
        run_canonical_hpo(config, family=args.family, provider=provider, device=device),
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
