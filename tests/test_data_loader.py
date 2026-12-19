from __future__ import annotations

from pathlib import Path

import pytest

from biomarker.config import DEFAULT_CACHE_DIR, EXTERNAL_ACCESSION, PRIMARY_ACCESSION
from biomarker.data_loader import (
    DataUnavailableError,
    deduplicate_technical_replicates,
    load_dataset,
)


def test_primary_cached_dataset_is_verified_and_paired():
    ds = load_dataset(PRIMARY_ACCESSION, DEFAULT_CACHE_DIR)
    assert ds.platform == "GPL570"
    assert ds.n_arrays == 120
    assert ds.n_probes == 54675
    assert ds.n_patients == 60
    assert ds.class_counts() == {"normal": 60, "tumor": 60}
    assert ds.expression.index.equals(ds.samples.index)
    assert not ds.expression.isna().any().any()
    assert float(ds.expression.min().min()) > 2.0
    assert float(ds.expression.max().max()) < 16.0  # already log2, not raw intensities
    assert all(set(part["label"].tolist()) == {0, 1} for _, part in ds.samples.groupby("patient_id"))
    assert ds.annotation_stats["usable_probe_rows"] == 42986
    assert ds.annotation_stats["unique_usable_symbols"] == 21655
    assert ds.annotation_stats["blank_symbol"] == 8893
    assert ds.annotation_stats["multi_symbol"] == 2796
    assert not ds.annotation["symbol"].str.contains("///", regex=False).any()
    assert ds.gene_map["205982_x_at"] == "SFTPC"


def test_external_cached_dataset_replicates_and_deduplication():
    ds = load_dataset(EXTERNAL_ACCESSION, DEFAULT_CACHE_DIR)
    assert ds.platform == "GPL570"
    assert ds.n_arrays == 78
    assert ds.n_patients == 36
    assert ds.class_counts() == {"normal": 39, "tumor": 39}
    replicates = ds.samples[ds.samples["is_technical_replicate"]]
    assert len(replicates) == 6
    assert set(replicates["patient_id"]) == {"30162", "40728", "41027"}
    assert not ds.expression.isna().any().any()

    grouped_expression, grouped_meta = deduplicate_technical_replicates(ds)
    assert grouped_expression.shape == (72, ds.n_probes)
    assert len(grouped_meta) == 72
    assert grouped_meta["label"].value_counts().to_dict() == {0: 36, 1: 36}
    assert (grouped_meta["n_arrays"] == 2).sum() == 6
    assert (grouped_meta["n_arrays"] == 1).sum() == 66
    # Averaging technical replicates must not alter a singleton row.
    singleton_id = grouped_meta.index[grouped_meta["n_arrays"] == 1][0]
    source_id = grouped_meta.loc[singleton_id, "sample_ids"][0]
    assert source_id in ds.expression.index
    assert (grouped_expression.loc[singleton_id] == ds.expression.loc[source_id]).all()


def test_offline_loader_fails_clearly_for_an_empty_cache(tmp_path: Path):
    with pytest.raises(DataUnavailableError, match="No cached raw data"):
        load_dataset(PRIMARY_ACCESSION, tmp_path, download=False)
