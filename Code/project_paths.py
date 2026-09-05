"""Shared repository paths and active Fusion condition contract."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "Data"
GRAPH_DATA_DIR = BASE_DIR / "Graph_data"
ISO_LOOKUP_PATH = DATA_DIR / "Iso_code_lookup.csv"
GRAVITY_RAW_DIR = DATA_DIR / "Gravity" / "raw_downloads"
GRAVITY_CSV_DIR = BASE_DIR / "Gravity" / "csvs"
DEFAULT_FUSION_VARIANT = "rolling"


def configured_temporary_root() -> Path:
    """Return the portable root for staged builds and bounded smoke fixtures."""
    configured = (
        os.environ.get("OECD_MIGRATION_TMP_ROOT")
        or os.environ.get("TMPDIR")
        or tempfile.gettempdir()
    )
    return Path(configured).expanduser().resolve()


@dataclass(frozen=True)
class FusionVariantSpec:
    """Explicit contract for one Fusion experiment variant."""

    label: str
    uses_rf_teacher: bool


FUSION_VARIANTS = (
    "rolling",
    "rf_distill",
)

FUSION_VARIANT_SPECS = {
    "rolling": FusionVariantSpec(
        label="Rolling-reference Fusion",
        uses_rf_teacher=False,
    ),
    "rf_distill": FusionVariantSpec(
        label="RF-distillation Fusion",
        uses_rf_teacher=True,
    ),
}


def fusion_variant_spec(variant: str = DEFAULT_FUSION_VARIANT) -> FusionVariantSpec:
    if variant not in FUSION_VARIANT_SPECS:
        allowed = ", ".join(sorted(FUSION_VARIANTS))
        raise ValueError(f"Unknown fusion variant '{variant}'. Allowed: {allowed}")
    return FUSION_VARIANT_SPECS[variant]


def fusion_variant_label(variant: str = DEFAULT_FUSION_VARIANT) -> str:
    return fusion_variant_spec(variant).label


def fusion_uses_rf_teacher(variant: str = DEFAULT_FUSION_VARIANT) -> bool:
    return fusion_variant_spec(variant).uses_rf_teacher


def fusion_cagrad_task_count(
    variant: str = DEFAULT_FUSION_VARIANT,
    *,
    kd_available: bool = True,
) -> int:
    """Main, five surge tasks, auxiliary MSE, and optional RF KD."""
    return 7 + int(fusion_uses_rf_teacher(variant) and kd_available)
