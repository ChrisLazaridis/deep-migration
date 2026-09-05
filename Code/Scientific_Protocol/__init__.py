"""Authoritative, fold-safe contracts for the scientific HPO protocol.

The package is intentionally independent from the legacy training scripts.
HPO adapters receive scoped capabilities and versioned artifacts; they do not
resolve global weights, result files, or full-period data on their own.
"""

from .constants import (
    BOOTSTRAP_REPLICATES,
    BOOTSTRAP_SEED,
    BROAD_MODEL_SEED,
    DEVELOPMENT_FOLDS,
    OUTER_TEST_YEARS,
    PROTOCOL_ID,
    SAMPLER_SEED,
    SHORTLIST_SEEDS,
)

__all__ = [
    "BOOTSTRAP_REPLICATES",
    "BOOTSTRAP_SEED",
    "BROAD_MODEL_SEED",
    "DEVELOPMENT_FOLDS",
    "OUTER_TEST_YEARS",
    "PROTOCOL_ID",
    "SAMPLER_SEED",
    "SHORTLIST_SEEDS",
]
