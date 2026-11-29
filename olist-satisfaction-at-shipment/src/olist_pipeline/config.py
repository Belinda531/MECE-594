"""Typed configuration for the Olist data pipeline.

Defaults live in the dataclasses below. ``config/config.yaml`` can override
any of them; unknown keys raise an error so typos never fail silently.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"

# Class encoding shared by every teammate. Do not change without telling the team.
CLASS_NAMES = {0: "Dissatisfied", 1: "Neutral", 2: "Satisfied"}


@dataclass
class PathsConfig:
    """Input and output folders (relative to the repository root)."""

    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    artifacts_dir: str = "artifacts"
    reports_dir: str = "reports"


@dataclass
class LabelsConfig:
    """Thresholds that turn a 1-5 review score into the 3-class target."""

    dissatisfied_max: int = 2
    neutral_score: int = 3


@dataclass
class SplitConfig:
    """Inclusive purchase-date bounds of the chronological train/val/test split."""

    train_start: str = "2017-01-01"
    train_end: str = "2018-05-31"
    val_start: str = "2018-06-01"
    val_end: str = "2018-06-30"
    test_start: str = "2018-07-01"
    test_end: str = "2018-08-31"


@dataclass
class HistoryConfig:
    """Windows and shrinkage for the as-of historical features."""

    window_days: int = 90
    platform_window_days: int = 30
    shrinkage: float = 20.0


@dataclass
class PrivacyConfig:
    """Pseudonymisation, k-anonymity audit and sensitive-proxy settings."""

    salt_env_var: str = "OLIST_PIPELINE_SALT"
    hash_length: int = 16
    k_anonymity_k: int = 5
    sensitive_proxy_columns: list[str] = field(
        default_factory=lambda: [
            "customer_state",
            "customer_region",
            "seller_state",
            "seller_region",
            "distance_km",
        ]
    )


@dataclass
class PreprocessingConfig:
    """Rare-level grouping and winsorisation quantiles (fitted on train only)."""

    rare_category_min_frequency: int = 200
    winsor_lower: float = 0.005
    winsor_upper: float = 0.995


@dataclass
class GeoConfig:
    """Bounding box used to discard geolocation points outside Brazil."""

    lat_min: float = -34.0
    lat_max: float = 6.0
    lng_min: float = -74.0
    lng_max: float = -34.0


@dataclass
class Config:
    """Top-level configuration object."""

    paths: PathsConfig = field(default_factory=PathsConfig)
    labels: LabelsConfig = field(default_factory=LabelsConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    history: HistoryConfig = field(default_factory=HistoryConfig)
    privacy: PrivacyConfig = field(default_factory=PrivacyConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    geo: GeoConfig = field(default_factory=GeoConfig)
    random_seed: int = 42


def _merge(obj: Any, overrides: dict[str, Any], path: str = "") -> None:
    """Recursively copy ``overrides`` onto the dataclass ``obj`` in place."""
    valid = {f.name for f in dataclasses.fields(obj)}
    for key, value in overrides.items():
        if key not in valid:
            raise KeyError(f"Unknown config key: {path}{key}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current) and isinstance(value, dict):
            _merge(current, value, path=f"{path}{key}.")
        else:
            setattr(obj, key, value)


def load_config(path: str | Path | None = None) -> Config:
    """Load the configuration, starting from defaults.

    Args:
        path: YAML file with overrides. ``None`` uses ``config/config.yaml`` if it
            exists, otherwise pure defaults.

    Returns:
        A fully populated :class:`Config`.
    """
    cfg = Config()
    candidate = Path(path) if path else DEFAULT_CONFIG_PATH
    if candidate.exists():
        with candidate.open("r", encoding="utf-8") as handle:
            overrides = yaml.safe_load(handle) or {}
        _merge(cfg, overrides)
    elif path:
        raise FileNotFoundError(f"Config file not found: {candidate}")
    return cfg


def resolve(path_str: str, base: Path | None = None) -> Path:
    """Resolve a (possibly relative) path against the repository root."""
    p = Path(path_str)
    return p if p.is_absolute() else (base or REPO_ROOT) / p
