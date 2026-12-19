from __future__ import annotations

import gzip

import numpy as np
import pandas as pd
import pytest

from biomarker.config import ExperimentConfig
from biomarker.custom_data import (
    CustomDataError,
    build_dataset_from_frames,
    build_uploaded_dataset,
    load_expression_bytes,
    load_metadata_bytes,
    make_synthetic_dataset,
    template_files,
    validate_experiment_dataset,
)
from biomarker.modeling import evaluate_nested


def test_synthetic_dataset_is_paired_simulated_and_evaluable():
    ds = make_synthetic_dataset(
        n_patients=16,
        n_genes=60,
        n_signal_genes=8,
        signal_strength=1.8,
        noise_sd=0.35,
        seed=7,
    )
    assert ds.kind == "synthetic"
    assert ds.expression.shape == (32, 60)
    assert ds.class_counts() == {"normal": 16, "tumor": 16}
    assert ds.n_patients == 16
    assert all(set(part["label"].tolist()) == {0, 1} for _, part in ds.samples.groupby("patient_id"))
    assert ds.expression.columns.tolist() == ds.annotation["symbol"].tolist()
    assert all(name.startswith("SYN_G") for name in ds.expression.columns)
    assert "not real genes" in ds.source_note.lower() or "not real genes" in ds.source_note
    assert ds.annotation_stats["planted_signal_genes"] == 8
    validate_experiment_dataset(ds)

    result = evaluate_nested(
        ds,
        ExperimentConfig(
            method="univariate_logistic",
            panel_size=5,
            n_splits=4,
            inner_splits=2,
            top_variance=30,
            n_bootstrap=30,
            random_state=42,
        ),
    )
    assert len(result.oof) == 32
    assert len(result.panel) == 5
    assert result.pooled_metrics["auc"] > 0.90  # the simulation has a strong planted rule


def test_template_files_roundtrip_through_upload_builder():
    templates = template_files()
    assert set(templates) == {"expression_template.csv", "metadata_template.csv"}
    ds = build_uploaded_dataset(
        templates["expression_template.csv"],
        "expression_template.csv",
        templates["metadata_template.csv"],
        "metadata_template.csv",
    )
    assert ds.kind == "custom"
    assert ds.expression.shape == (24, 40)
    assert ds.n_patients == 12
    assert ds.class_counts() == {"normal": 12, "tumor": 12}
    assert ds.n_genes_usable == 40
    assert ds.annotation_stats["usable_probe_rows"] == 40
    assert "expression_template.csv" in ds.source_note
    result = evaluate_nested(ds, ExperimentConfig(n_bootstrap=30))
    assert len(result.panel) == 15
    assert result.pooled_metrics["auc"] > 0.80


def test_expression_orientation_delimiters_gzip_and_log_transform():
    csv_bytes = b"feature,S1,S2\nGENE1,1.0,2.0\nGENE2,3.0,4.0\n"
    expression = load_expression_bytes(csv_bytes, "expr.csv", orientation="samples_in_columns")
    assert expression.index.tolist() == ["S1", "S2"]
    assert expression.columns.tolist() == ["GENE1", "GENE2"]
    assert float(expression.loc["S2", "GENE2"]) == 4.0

    tsv_gz = gzip.compress(b"sample_id\tGENE1\tGENE2\nS1\t1\t2\nS2\t3\t4\n")
    expression2 = load_expression_bytes(tsv_gz, "expr.tsv.gz")
    assert expression2.index.tolist() == ["S1", "S2"]
    assert expression2.loc["S2", "GENE2"] == 4.0

    transformed = load_expression_bytes(csv_bytes, "expr.csv", orientation="samples_in_columns", log2_transform=True)
    assert transformed.loc["S1", "GENE1"] == pytest.approx(1.0)
    assert transformed.loc["S2", "GENE2"] == pytest.approx(np.log2(5.0), rel=1e-6)
    with pytest.raises(CustomDataError, match="negative"):
        load_expression_bytes(b"sample_id,G1,G2\nS1,-1,2\nS2,1,2\n", "expr.csv", log2_transform=True)


def test_metadata_aliases_labels_and_missing_patient_fallback():
    raw = (
        b"Sample ID,Diagnosis,Donor,Title\n"
        b"S1,Control,P1,Normal one\n"
        b"S2,Cancer,P1,Tumor one\n"
        b"S3,Healthy,,Control two\n"
    )
    meta = load_metadata_bytes(raw, "meta.csv")
    assert meta.loc["S1", "label"] == 0
    assert meta.loc["S2", "label"] == 1
    assert meta.loc["S2", "label_name"] == "tumor"
    assert meta.loc["S1", "patient_id"] == "P1"
    assert meta.loc["S3", "patient_id"] == "S3"  # missing patient_id becomes its own group
    assert meta.loc["S2", "title"] == "Tumor one"
    with pytest.raises(CustomDataError, match="Unrecognized label"):
        load_metadata_bytes(b"sample_id,label\nS1,mystery\n", "meta.csv")
    with pytest.raises(CustomDataError, match="duplicate sample_id"):
        load_metadata_bytes(b"sample_id,label\nS1,tumor\nS1,normal\n", "meta.csv")
    with pytest.raises(CustomDataError, match="missing the label"):
        load_metadata_bytes(b"sample_id,whatever\nS1,x\n", "meta.csv")


def test_upload_validation_errors_are_actionable():
    with pytest.raises(CustomDataError, match="fully numeric"):
        load_expression_bytes(b"sample_id,G1,G2\nS1,1,not_a_number\nS2,2,4\n", "expr.csv")
    with pytest.raises(CustomDataError, match="Duplicate column"):
        load_expression_bytes(b"sample_id,G1,G1\nS1,1,2\nS2,3,4\n", "expr.csv")
    templates = template_files()
    with pytest.raises(CustomDataError, match=r"missing \d+ expression sample"):
        build_uploaded_dataset(
            templates["expression_template.csv"],
            "expr.csv",
            b"sample_id,label\nexpr_only,tumor\n",
            "meta.csv",
        )
    # The tiny table has too few genes for the configured nested evaluation.
    tiny_expr = load_expression_bytes(b"sample_id,A,B,C,D\nS1,1,2,3,4\nS2,2,3,4,5\n", "expr.csv")
    meta = load_metadata_bytes(b"sample_id,label\nS1,normal\nS2,tumor\n", "meta.csv")
    tiny = build_dataset_from_frames(tiny_expr, meta)
    with pytest.raises(CustomDataError, match="at least 20 usable genes"):
        validate_experiment_dataset(tiny)


def test_gene_symbol_and_gpl570_probe_feature_mapping():
    meta = load_metadata_bytes(
        b"sample_id,label,patient_id\nS1,normal,P1\nS2,tumor,P1\nS3,normal,P2\nS4,tumor,P2\n",
        "meta.csv",
    )
    # Gene-level identity mapping rejects case-insensitive duplicate symbols.
    expr_symbols = pd.DataFrame(
        {"TP53": [1.0, 2.0, 3.0, 4.0], "tp53": [2.0, 3.0, 4.0, 5.0]},
        index=["S1", "S2", "S3", "S4"],
    )
    with pytest.raises(CustomDataError, match="Duplicate gene symbols"):
        build_dataset_from_frames(expr_symbols, meta, feature_type="gene_symbol")

    gpl = pd.DataFrame(
        {"probe_id": ["p1", "p2", "p3"], "symbol": ["GENE_A", "GENE_B", "GENE_C"]}
    )
    expr_probes = pd.DataFrame(
        {
            "p1": [1.0, 2.0, 3.0, 4.0],
            "p2": [3.0, 4.0, 5.0, 6.0],
            "p3": [5.0, 6.0, 7.0, 8.0],
            "unmapped_probe": [7.0, 8.0, 9.0, 10.0],
        },
        index=["S1", "S2", "S3", "S4"],
    )
    probe_ds = build_dataset_from_frames(
        expr_probes,
        meta,
        feature_type="auto",  # 3/4 overlap => GPL570 mode
        gpl570_annotation=gpl,
        title="Probe-level upload",
    )
    assert probe_ds.annotation["probe_id"].tolist() == ["p1", "p2", "p3"]
    assert probe_ds.annotation["symbol"].tolist() == ["GENE_A", "GENE_B", "GENE_C"]
    assert probe_ds.annotation_stats["total_rows"] == 4
    assert probe_ds.annotation_stats["blank_symbol"] == 1
    assert probe_ds.annotation_stats["usable_probe_rows"] == 3
    assert "GPL570 probes mapped" in probe_ds.platform
