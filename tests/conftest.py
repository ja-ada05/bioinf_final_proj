from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biomarker.data_loader import Dataset


@pytest.fixture
def synthetic_dataset() -> Dataset:
    """Small paired dataset with a strong, deliberately planted tumor signal."""
    rng = np.random.default_rng(7)
    n_patients = 16
    n_genes = 30
    probes_per_gene = 2
    probes = [f"probe_{g}_{replicate}" for g in range(n_genes) for replicate in range(probes_per_gene)]
    symbols = [f"GENE{g}" for g in range(n_genes)]
    annotation = pd.DataFrame(
        {
            "probe_id": probes,
            "symbol": [g for g in symbols for _ in range(probes_per_gene)],
        }
    )

    rows = []
    sample_ids = []
    for patient in range(n_patients):
        for label, label_name in ((0, "normal"), (1, "tumor")):
            sample_id = f"GSM{patient:03d}{'T' if label else 'N'}"
            sample_ids.append(sample_id)
            rows.append(
                {
                    "sample_id": sample_id,
                    "title": f"Patient {patient} {'Tumor' if label else 'Normal'}",
                    "label": label,
                    "label_name": label_name,
                    "patient_id": f"P{patient}",
                    "group_id": f"SYN::P{patient}",
                    "tissue_description": label_name,
                    "is_technical_replicate": False,
                }
            )
    samples = pd.DataFrame(rows, index=pd.Index(sample_ids, name="sample_id"))
    values = rng.normal(loc=7.0, scale=0.35, size=(len(sample_ids), len(probes))).astype(np.float32)
    tumor_mask = samples["label"].to_numpy() == 1
    # First five genes shift strongly upward in tumor; the sixth shifts down.
    for gene in range(5):
        columns = [probes.index(f"probe_{gene}_{rep}") for rep in range(probes_per_gene)]
        values[np.ix_(tumor_mask, columns)] += 2.4
    columns = [probes.index(f"probe_5_{rep}") for rep in range(probes_per_gene)]
    values[np.ix_(tumor_mask, columns)] -= 2.0
    expression = pd.DataFrame(values, index=samples.index, columns=probes)
    return Dataset(
        accession="SYNTHETIC",
        title="Synthetic paired expression dataset for unit tests",
        platform="GPL_TEST",
        expression=expression,
        annotation=annotation,
        samples=samples,
        annotation_stats={
            "total_rows": len(probes),
            "blank_symbol": 0,
            "multi_symbol": 0,
            "usable_probe_rows": len(probes),
            "unique_usable_symbols": n_genes,
        },
        source_note="Synthetic; not biological data.",
    )
