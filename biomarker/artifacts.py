"""Save and load the precomputed, locked reference analysis."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib

from .config import DEFAULT_CACHE_DIR

SCHEMA_VERSION = 1


def reference_artifact_path(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "results" / "reference_artifact.joblib"


def reference_summary_path(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "results" / "reference_summary.json"


def save_reference_artifact(payload: dict[str, Any], cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    path = reference_artifact_path(cache_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(payload, tmp, compress=3)
    os.replace(tmp, path)
    return path


def load_reference_artifact(cache_dir: str | Path = DEFAULT_CACHE_DIR) -> dict[str, Any]:
    path = reference_artifact_path(cache_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing reference artifact at {path}. Run `python scripts/build_demo.py` once "
            "to prepare the offline demo."
        )
    payload = joblib.load(path)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(
            f"Reference artifact schema {payload.get('schema_version')} != {SCHEMA_VERSION}; "
            "rebuild with scripts/build_demo.py."
        )
    return payload
