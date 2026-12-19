"""GEO data acquisition, dataset-specific label parsing, and local caching."""

from __future__ import annotations

import gzip
import os
import pickle
import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import DEFAULT_CACHE_DIR, EXTERNAL_ACCESSION, PRIMARY_ACCESSION


class DataUnavailableError(RuntimeError):
    """Raised when a requested dataset is neither cached nor downloadable."""


@dataclass
class Dataset:
    """A GEO expression dataset with verified sample metadata.

    expression: samples x probes, indexed by GSM accession, values in log2 scale.
    annotation: only unambiguous single-symbol probes, columns ``probe_id`` and
        ``symbol``. Blank and multi-symbol probes are excluded explicitly.
    samples: one row per array, indexed by the same GSMs as expression, with
        ``label`` (1=tumor, 0=normal), ``patient_id`` and replicate information.
    """

    accession: str
    title: str
    platform: str
    expression: pd.DataFrame
    annotation: pd.DataFrame
    samples: pd.DataFrame
    annotation_stats: dict[str, int] = field(default_factory=dict)
    source_note: str = ""
    kind: str = "geo"

    @property
    def n_arrays(self) -> int:
        return int(self.expression.shape[0])

    @property
    def n_probes(self) -> int:
        return int(self.expression.shape[1])

    @property
    def n_patients(self) -> int:
        return int(self.samples["patient_id"].nunique())

    @property
    def n_genes_usable(self) -> int:
        return int(self.annotation["symbol"].nunique())

    @property
    def gene_map(self) -> dict[str, str]:
        """Map only unambiguous single-symbol probes to their gene symbol."""
        return dict(zip(self.annotation["probe_id"], self.annotation["symbol"], strict=True))

    def class_counts(self) -> dict[str, int]:
        counts = self.samples["label_name"].value_counts().to_dict()
        return {"normal": int(counts.get("normal", 0)), "tumor": int(counts.get("tumor", 0))}


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def _save_pickled_gzip(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as handle:
        pickle.dump(obj, handle, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)


def _load_pickled_gzip(path: Path) -> Any:
    with gzip.open(path, "rb") as handle:
        return pickle.load(handle)


def raw_soft_path(accession: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "raw" / f"{accession}_family.soft.gz"


def processed_path(accession: str, cache_dir: str | Path = DEFAULT_CACHE_DIR) -> Path:
    return Path(cache_dir) / "processed" / f"{accession}.pkl.gz"


def download_family_soft(
    accession: str, cache_dir: str | Path = DEFAULT_CACHE_DIR, force: bool = False
) -> Path:
    """Download a GEO family-SOFT file into cache/raw using GEOparse."""
    dest = raw_soft_path(accession, cache_dir)
    if dest.exists() and not force:
        return dest
    raw_dir = dest.parent
    raw_dir.mkdir(parents=True, exist_ok=True)
    try:
        import GEOparse
        from GEOparse.logger import set_verbosity

        set_verbosity("ERROR")
        GEOparse.get_GEO(accession, destdir=str(raw_dir), silent=True)
    except Exception as exc:  # network errors should carry an actionable message
        raise DataUnavailableError(
            f"Could not download {accession} from GEO. The application can still run "
            f"from an existing cache; expected raw file: {dest}"
        ) from exc
    if not dest.exists():
        # Some GEOparse versions can use a slightly different cache name.
        candidates = list(raw_dir.glob(f"{accession}*soft*.gz"))
        if not candidates:
            raise DataUnavailableError(f"GEOparse finished but no raw file was found in {raw_dir}")
        dest = candidates[0]
    return dest


def _load_geo(accession: str, cache_dir: str | Path, download: bool) -> Any:
    """Load GEOparse from the local family-SOFT; download only when allowed."""
    path = raw_soft_path(accession, cache_dir)
    if not path.exists():
        if not download:
            raise DataUnavailableError(
                f"No cached raw data for {accession} at {path}. Run "
                "`python scripts/prepare_cache.py` while online first."
            )
        path = download_family_soft(accession, cache_dir)

    import GEOparse
    from GEOparse.logger import set_verbosity

    set_verbosity("ERROR")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        # filepath explicitly prevents a network round-trip when the cache exists.
        return GEOparse.get_GEO(filepath=str(path), silent=True)


def _annotation_from_gpl(gpl: Any) -> tuple[pd.DataFrame, dict[str, int]]:
    table = gpl.table.copy()
    symbol_col = None
    for candidate in ("Gene Symbol", "Gene symbol", "Gene_Symbol"):
        if candidate in table.columns:
            symbol_col = candidate
            break
    if symbol_col is None:
        raise ValueError(f"Could not find a gene-symbol column in GPL table: {list(table.columns)}")
    if "ID" not in table.columns:
        raise ValueError("GPL table has no ID column")

    probe_ids = table["ID"].astype(str).str.strip()
    symbols = table[symbol_col].fillna("").astype(str).str.strip()
    blank = symbols.eq("")
    multi = symbols.str.contains("///", regex=False)
    usable = ~blank & ~multi & probe_ids.ne("")
    ann = pd.DataFrame({"probe_id": probe_ids[usable], "symbol": symbols[usable]})
    ann = ann.drop_duplicates("probe_id", keep="first").reset_index(drop=True)
    stats = {
        "total_rows": int(len(table)),
        "blank_symbol": int(blank.sum()),
        "multi_symbol": int(multi.sum()),
        "usable_probe_rows": int(usable.sum()),
        "unique_usable_symbols": int(ann["symbol"].nunique()),
    }
    return ann, stats


def _find_characteristic(phenotype: pd.DataFrame, suffix: str) -> str:
    matches = [c for c in phenotype.columns if c.startswith("characteristics_") and c.lower().endswith(suffix)]
    if not matches:
        raise ValueError(f"No characteristic column ending with {suffix!r}: {list(phenotype.columns)}")
    return matches[0]


def _parse_primary_samples(phenotype: pd.DataFrame, accession: str) -> pd.DataFrame:
    p = phenotype.copy()
    sample_ids = p["geo_accession"].astype(str)
    titles = p["title"].astype(str)
    tissue_col = _find_characteristic(p, "tissue")
    tissue = p[tissue_col].astype(str).str.strip()
    title_parts = titles.str.extract(r"(\d+)([TN])$")
    if title_parts.isna().any().any():
        raise ValueError("Could not parse a patient ID and T/N suffix from every GSE19804 title")

    def _tissue_label(value: str) -> int:
        v = value.lower()
        if "normal" in v:
            return 0
        if "cancer" in v or "tumor" in v:
            return 1
        raise ValueError(f"Unrecognized GSE19804 tissue label: {value!r}")

    labels = tissue.map(_tissue_label).astype(int)
    suffix_labels = title_parts[1].map({"T": 1, "N": 0}).astype(int)
    if not np.array_equal(labels.to_numpy(), suffix_labels.to_numpy()):
        raise ValueError("GSE19804 tissue characteristic disagrees with the T/N title suffix")
    patient_id = title_parts[0].astype(str)
    if any(set(grp["label"].tolist()) != {0, 1} for _, grp in pd.DataFrame({"patient_id": patient_id, "label": labels}).groupby("patient_id")):
        raise ValueError("Every GSE19804 patient should have both tumor and normal tissue")

    meta = pd.DataFrame(
        {
            "sample_id": sample_ids.to_numpy(),
            "title": titles.to_numpy(),
            "label": labels.to_numpy(),
            "label_name": np.where(labels.to_numpy() == 1, "tumor", "normal"),
            "patient_id": patient_id.to_numpy(),
            "group_id": accession + "::" + patient_id.to_numpy(),
            "tissue_description": tissue.to_numpy(),
            "is_technical_replicate": titles.str.contains("_rep", regex=False).to_numpy(),
        },
        index=pd.Index(sample_ids, name="sample_id"),
    )
    for suffix, name in (("gender", "gender"), ("age", "age"), ("stage", "stage")):
        try:
            meta[name] = p[_find_characteristic(p, suffix)].astype(str).to_numpy()
        except ValueError:
            pass
    return meta


def _parse_external_samples(phenotype: pd.DataFrame, accession: str) -> pd.DataFrame:
    p = phenotype.copy()
    sample_ids = p["geo_accession"].astype(str)
    titles = p["title"].astype(str)
    patient_col = _find_characteristic(p, "patient")
    sample_col = _find_characteristic(p, "sample")
    patient_id = p[patient_col].astype(str).str.strip()
    label_text = p[sample_col].astype(str).str.strip().str.lower()
    labels = label_text.map({"normal": 0, "tumor": 1})
    if labels.isna().any():
        raise ValueError(f"Unrecognized GSE15471 tissue labels: {sorted(label_text[labels.isna()].unique())}")
    labels = labels.astype(int)
    meta = pd.DataFrame(
        {
            "sample_id": sample_ids.to_numpy(),
            "title": titles.to_numpy(),
            "label": labels.to_numpy(),
            "label_name": np.where(labels.to_numpy() == 1, "tumor", "normal"),
            "patient_id": patient_id.to_numpy(),
            "group_id": accession + "::" + patient_id.to_numpy(),
            "tissue_description": label_text.to_numpy(),
            "is_technical_replicate": titles.str.contains("_rep", regex=False).to_numpy(),
        },
        index=pd.Index(sample_ids, name="sample_id"),
    )
    return meta


def parse_geo_object(gse: Any, accession: str) -> Dataset:
    """Convert a GEOparse GSE object into our validated, tidy Dataset."""
    expression = gse.pivot_samples("VALUE").astype("float32").T.copy()
    expression.index = pd.Index([str(x) for x in expression.index], name="sample_id")
    if expression.isna().any().any():
        raise ValueError(f"{accession}: expression matrix contains missing values")
    if not expression.index.is_unique:
        raise ValueError(f"{accession}: duplicate sample identifiers")
    if len(gse.gpls) != 1:
        raise ValueError(f"{accession}: expected exactly one platform, got {list(gse.gpls)}")
    gpl = next(iter(gse.gpls.values()))
    platform = str(getattr(gpl, "name", next(iter(gse.gpls))))
    annotation, stats = _annotation_from_gpl(gpl)
    annotation = annotation[annotation["probe_id"].isin(expression.columns)].reset_index(drop=True)

    phenotype = gse.phenotype_data.copy()
    if str(phenotype.index.name or "") == "sample_id" or "geo_accession" in phenotype.columns:
        if "geo_accession" in phenotype.columns:
            p = phenotype.copy()
            p.index = p["geo_accession"].astype(str)
        else:
            p = phenotype.copy()
            p.index = p.index.astype(str)
    else:
        raise ValueError(f"{accession}: phenotype table has no geo_accession column")
    p.index.name = "sample_id"
    p = p.reindex(expression.index)
    if p.isna().all(axis=1).any():
        raise ValueError(f"{accession}: at least one expression sample has no phenotype row")

    if accession == PRIMARY_ACCESSION:
        meta = _parse_primary_samples(p, accession)
        title = (
            "Genome-wide screening of transcriptional modulation in non-smoking "
            "female lung cancer in Taiwan"
        )
        note = (
            "Public GEO cohort: 60 paired primary lung tumors and adjacent normal tissue "
            "from 60 patients; GPL570; RMA-normalized log2 values."
        )
    elif accession == EXTERNAL_ACCESSION:
        meta = _parse_external_samples(p, accession)
        title = "Whole-Tissue Gene Expression Study of Pancreatic Ductal Adenocarcinoma"
        note = (
            "Public GEO cohort: pancreatic ductal adenocarcinoma and adjacent normal "
            "pancreas; GPL570; RMA-normalized log2 values. Technical replicate arrays "
            "are flagged; this is a different cancer type, not same-task validation."
        )
    else:
        raise ValueError(f"Unsupported accession: {accession}")

    if p.index.tolist() != expression.index.tolist():
        raise ValueError(f"{accession}: phenotype and expression sample order could not be aligned")

    return Dataset(
        accession=accession,
        title=title,
        platform=platform,
        expression=expression,
        annotation=annotation,
        samples=meta,
        annotation_stats=stats,
        source_note=note,
    )


def load_dataset(
    accession: str,
    cache_dir: str | Path = DEFAULT_CACHE_DIR,
    *,
    refresh: bool = False,
    download: bool = False,
) -> Dataset:
    """Load a validated Dataset from processed cache, parsing raw GEO when needed.

    ``download=False`` is the offline-safe default used by the GUI. CLI preparation
    passes ``download=True`` and is the only path that may contact GEO.
    """
    if accession not in (PRIMARY_ACCESSION, EXTERNAL_ACCESSION):
        raise ValueError(f"Unsupported accession: {accession}")
    processed = processed_path(accession, cache_dir)
    if processed.exists() and not refresh:
        return _load_pickled_gzip(processed)

    gse = _load_geo(accession, cache_dir, download=download)
    ds = parse_geo_object(gse, accession)
    _save_pickled_gzip(processed, ds)
    return ds


def load_all_datasets(
    cache_dir: str | Path = DEFAULT_CACHE_DIR, *, refresh: bool = False, download: bool = False
) -> tuple[Dataset, Dataset]:
    primary = load_dataset(PRIMARY_ACCESSION, cache_dir, refresh=refresh, download=download)
    external = load_dataset(EXTERNAL_ACCESSION, cache_dir, refresh=refresh, download=download)
    return primary, external


# ---- derived evaluation frames -------------------------------------------------


def deduplicate_technical_replicates(dataset: Dataset) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Average technical replicates within each (patient, tissue) group.

    Returns (expression, samples) for one row per patient and tissue. The result is
    72 rows for GSE15471. This uses expression values only, never labels.
    """
    if not dataset.samples.index.equals(dataset.expression.index):
        raise ValueError("Dataset sample and expression indexes differ")
    key = (
        dataset.samples["patient_id"].astype(str)
        + "::"
        + dataset.samples["label_name"].astype(str)
    )
    key = pd.Series(key.to_numpy(), index=dataset.samples.index, name="__group_key")

    expression_with_key = dataset.expression.copy()
    expression_with_key["__group_key"] = key
    group_mean = expression_with_key.groupby("__group_key", sort=True).mean()
    group_mean.index.name = "sample_id"

    meta = dataset.samples.copy()
    meta["sample_id"] = meta.index.to_numpy()
    meta["__group_key"] = key
    out_samples = meta.groupby("__group_key", sort=True).agg(
        patient_id=("patient_id", "first"),
        label=("label", "first"),
        label_name=("label_name", "first"),
        group_id=("group_id", "first"),
        n_arrays=("sample_id", "size"),
        sample_ids=("sample_id", lambda s: list(s)),
        title=("title", lambda s: "mean(" + ",".join(sorted(s.astype(str))) + ")"),
        is_technical_replicate=("is_technical_replicate", "first"),
    )
    out_samples.index.name = "sample_id"
    out_samples = out_samples.reindex(group_mean.index)
    if not out_samples.index.equals(group_mean.index):
        raise ValueError("Failed to align grouped metadata with grouped expression")
    return group_mean, out_samples
