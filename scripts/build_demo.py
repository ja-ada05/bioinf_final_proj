"""Build the locked reference analysis, external transfer check, and annotation cache."""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import sklearn
import shap

from biomarker import __version__
from biomarker.annotations import fetch_annotation_bundle
from biomarker.artifacts import (
    SCHEMA_VERSION,
    reference_summary_path,
    save_reference_artifact,
)
from biomarker.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_ENRICHR_LIBRARIES,
    EXTERNAL_ACCESSION,
    METHOD_LABELS,
    PRIMARY_ACCESSION,
    REFERENCE_METHOD,
    REFERENCE_PANEL_SIZE,
    ExperimentConfig,
)
from biomarker.data_loader import load_dataset
from biomarker.modeling import evaluate_external_transfer, evaluate_nested
from biomarker.report import build_deterministic_report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--method", choices=sorted(METHOD_LABELS), default=REFERENCE_METHOD)
    parser.add_argument("--panel-size", type=int, default=REFERENCE_PANEL_SIZE)
    parser.add_argument("--skip-annotations", action="store_true")
    args = parser.parse_args()

    config = ExperimentConfig(method=args.method, panel_size=args.panel_size)
    print("[build] configuration:", config.to_dict())
    primary = load_dataset(PRIMARY_ACCESSION, args.cache_dir, download=False)
    external = load_dataset(EXTERNAL_ACCESSION, args.cache_dir, download=False)

    def progress(message: str) -> None:
        print(f"[evaluate] {message}", flush=True)

    print("[build] running nested patient-grouped evaluation ...", flush=True)
    evaluation = evaluate_nested(primary, config, progress=progress)
    print(
        f"[evaluate] pooled AUC={evaluation.pooled_metrics['auc']:.4f}; "
        f"95% patient-bootstrap CI={evaluation.ci['auc_95ci']}; "
        f"elapsed={evaluation.elapsed_seconds:.1f}s"
    )
    print(evaluation.panel[["rank", "gene", "importance", "direction"]].to_string(index=False))

    print("[build] applying the locked primary model to exploratory GSE15471 ...", flush=True)
    external_result = evaluate_external_transfer(evaluation.final_pipeline, external)
    print(
        f"[external] deduplicated n={external_result['n_arrays_after_deduplication']}; "
        f"AUC={external_result['auc_deduplicated']:.4f}; raw-array sensitivity AUC="
        f"{external_result['auc_all_arrays_sensitivity']:.4f}"
    )

    panel_genes = evaluation.panel["gene"].tolist()
    bundle: dict[str, Any] | None = None
    deterministic_markdown = ""
    if not args.skip_annotations:
        print("[build] fetching/caching MyGene.info and Enrichr annotations ...", flush=True)
        bundle = fetch_annotation_bundle(
            panel_genes, args.cache_dir, libraries=DEFAULT_ENRICHR_LIBRARIES, offline=False
        )
        status_counts: dict[str, int] = {}
        for entry in bundle["mygene"]:
            status_counts[entry["status"]] = status_counts.get(entry["status"], 0) + 1
        print("[annotations] MyGene statuses:", status_counts)
        for library, result in bundle["enrichr"].items():
            print(f"[annotations] Enrichr {library}: {result['status']} ({len(result.get('terms', []))} terms)")
        deterministic_markdown = build_deterministic_report(bundle)
        reports_dir = args.cache_dir / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "reference_deterministic.md").write_text(deterministic_markdown, encoding="utf-8")

    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "application_version": __version__,
        "created_at": created_at,
        "is_reference_configuration": bool(
            args.method == REFERENCE_METHOD and args.panel_size == REFERENCE_PANEL_SIZE
        ),
        "config": config.to_dict(),
        "evaluation": evaluation,
        "external": external_result,
        "annotation_bundle": bundle,
        "deterministic_report": deterministic_markdown,
        "data_summary": {
            "primary": {
                "accession": primary.accession,
                "title": primary.title,
                "platform": primary.platform,
                "n_arrays": primary.n_arrays,
                "n_probes": primary.n_probes,
                "n_patients": primary.n_patients,
                "n_usable_genes": primary.n_genes_usable,
                "class_counts": primary.class_counts(),
                "annotation_stats": primary.annotation_stats,
            },
            "external": {
                "accession": external.accession,
                "title": external.title,
                "platform": external.platform,
                "n_arrays": external.n_arrays,
                "n_probes": external.n_probes,
                "n_patients": external.n_patients,
                "n_usable_genes": external.n_genes_usable,
                "class_counts": external.class_counts(),
                "annotation_stats": external.annotation_stats,
            },
        },
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
        },
    }
    artifact_path = save_reference_artifact(payload, args.cache_dir)
    print(f"[build] wrote {artifact_path}")

    summary = {
        "created_at": created_at,
        "config": config.to_dict(),
        "pooled_metrics": evaluation.pooled_metrics,
        "bootstrap_95ci": evaluation.ci,
        "fold_metrics": evaluation.fold_metrics.to_dict(orient="records"),
        "panel": evaluation.panel.to_dict(orient="records"),
        "external": {k: v for k, v in external_result.items() if k != "predictions"},
        "annotation_statuses": {
            "mygene": [entry.get("status") for entry in (bundle or {}).get("mygene", [])],
            "enrichr": {
                k: v.get("status") for k, v in ((bundle or {}).get("enrichr", {}) or {}).items()
            },
        },
        "elapsed_seconds": evaluation.elapsed_seconds,
        "software": payload["software"],
    }
    summary_path = reference_summary_path(args.cache_dir)
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[build] wrote {summary_path}")


if __name__ == "__main__":
    main()
