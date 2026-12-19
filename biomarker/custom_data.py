"""Synthetic and uploaded expression datasets for exploratory use in the demo.

Custom datasets are kept in the Streamlit session only. They never overwrite the
validated GEO cache or the locked primary reference artifact, and they are always
presented as exploratory rather than clinical evidence.
"""

from __future__ import annotations

import csv
import gzip
import io
import re
from typing import Any

import numpy as np
import pandas as pd

from .data_loader import Dataset

MIN_USABLE_GENES = 20
MIN_PATIENTS_PER_CLASS = 5


class CustomDataError(ValueError):
    """User-facing validation error for an uploaded or synthetic dataset."""


def _feature_columns(n: int) -> list[str]:
    return [f"SYN_G{i + 1:04d}" for i in range(n)]


def make_synthetic_dataset(
    *,
    n_patients: int = 60,
    n_genes: int = 200,
    n_signal_genes: int = 20,
    signal_strength: float = 1.1,
    noise_sd: float = 0.45,
    patient_sd: float = 0.35,
    seed: int = 42,
) -> Dataset:
    """Create a paired, gene-level simulated expression dataset.

    Feature names are intentionally ``SYN_G...`` so they cannot be mistaken for
    real genes. Some features have a planted tumor effect; the rest are null.
    A shared patient/gene baseline induces realistic within-patient correlation.
    """
    if not 6 <= n_patients <= 300:
        raise CustomDataError("n_patients must be between 6 and 300")
    if not MIN_USABLE_GENES <= n_genes <= 5000:
        raise CustomDataError(f"n_genes must be between {MIN_USABLE_GENES} and 5000")
    if not 1 <= n_signal_genes <= n_genes:
        raise CustomDataError("n_signal_genes must be between 1 and n_genes")
    if not 0.0 <= signal_strength <= 10.0:
        raise CustomDataError("signal_strength must be between 0 and 10")
    if not 0.05 <= noise_sd <= 5.0 or not 0.0 <= patient_sd <= 5.0:
        raise CustomDataError("noise_sd/patient_sd are outside the supported range")

    rng = np.random.default_rng(int(seed))
    patient_gene = rng.normal(0.0, patient_sd, size=(n_patients, n_genes))
    shared_tissue_baseline = rng.normal(7.0, 0.35, size=(1, n_genes))
    normal = shared_tissue_baseline + patient_gene + rng.normal(0.0, noise_sd, size=(n_patients, n_genes))
    tumor = shared_tissue_baseline + patient_gene + rng.normal(0.0, noise_sd, size=(n_patients, n_genes))
    signs = np.where(np.arange(n_signal_genes) % 2 == 0, 1.0, -1.0)
    magnitudes = rng.uniform(0.75, 1.25, size=n_signal_genes) * float(signal_strength) * signs
    tumor[:, :n_signal_genes] += magnitudes

    features = _feature_columns(n_genes)
    sample_ids: list[str] = []
    sample_rows: list[dict[str, Any]] = []
    expression_rows: list[np.ndarray] = []
    for patient in range(n_patients):
        for label, label_name, suffix, title_part in (
            (0, "normal", "N", "Normal"),
            (1, "tumor", "T", "Tumor"),
        ):
            sample_id = f"SYN_P{patient + 1:03d}_{suffix}"
            sample_ids.append(sample_id)
            sample_rows.append(
                {
                    "sample_id": sample_id,
                    "title": f"Synthetic {title_part} {patient + 1:03d}",
                    "label": label,
                    "label_name": label_name,
                    "patient_id": f"SYN_P{patient + 1:03d}",
                    "group_id": f"SYNTHETIC::SYN_P{patient + 1:03d}",
                    "tissue_description": "synthetic normal" if label == 0 else "synthetic tumor",
                    "is_technical_replicate": False,
                }
            )
            expression_rows.append(normal[patient] if label == 0 else tumor[patient])

    samples = pd.DataFrame(sample_rows).set_index("sample_id")
    samples.index.name = "sample_id"
    expression = pd.DataFrame(
        np.vstack(expression_rows).astype(np.float32),
        index=samples.index,
        columns=features,
    )
    annotation = pd.DataFrame({"probe_id": features, "symbol": features})
    return Dataset(
        accession="SYNTHETIC",
        title=(
            f"Simulated paired expression dataset — {n_patients} patients, {n_genes} features, "
            f"seed {seed}"
        ),
        platform="synthetic gene-level values (not a real platform)",
        expression=expression,
        annotation=annotation,
        samples=samples,
        annotation_stats={
            "total_rows": n_genes,
            "blank_symbol": 0,
            "multi_symbol": 0,
            "usable_probe_rows": n_genes,
            "unique_usable_symbols": n_genes,
            "planted_signal_genes": n_signal_genes,
        },
        source_note=(
            f"Locally simulated paired log2-like values: {n_patients} patients, {n_genes} features, "
            f"signal planted in the first {n_signal_genes} features only (strength {signal_strength:g}; "
            f"noise sd {noise_sd:g}; patient sd {patient_sd:g}). Synthetic identifiers are not real genes."
        ),
        kind="synthetic",
    )


def _decode_table(data: bytes, filename: str, *, index_col: int | None = 0) -> pd.DataFrame:
    name = filename.lower()
    compressed = name.endswith(".gz")
    base = name[:-3] if compressed else name
    if base.endswith(".csv"):
        sep = ","
    elif base.endswith((".tsv", ".tab", ".txt")):
        sep = "\t"
    else:
        raise CustomDataError(
            f"Unsupported file type for {filename!r}. Use .csv, .tsv, .tab, .txt (optionally .gz)."
        )
    if not data:
        raise CustomDataError(f"{filename!r} is empty")
    try:
        header_bytes = gzip.decompress(data) if compressed else data
        first_line = header_bytes.decode("utf-8-sig").split("\n", 1)[0].rstrip("\r")
        header = [cell.strip() for cell in next(csv.reader([first_line], delimiter=sep))]
        duplicate_headers = sorted({cell for cell in header if header.count(cell) > 1})
        if duplicate_headers:
            raise CustomDataError(
                f"Duplicate column names in {filename!r}: {duplicate_headers}. "
                "Every sample/feature/metadata column must have a unique header."
            )
        frame = pd.read_csv(
            io.BytesIO(data),
            sep=sep,
            compression="gzip" if compressed else None,
            index_col=index_col,
            encoding="utf-8-sig",
        )
    except CustomDataError:
        raise
    except Exception as exc:
        raise CustomDataError(
            f"Could not parse {filename!r} as a {'comma' if sep == ',' else 'tab'}-delimited table: {exc}"
        ) from exc
    if frame.empty:
        raise CustomDataError(f"{filename!r} contains no data rows")
    return frame


def load_expression_bytes(
    data: bytes,
    filename: str,
    *,
    orientation: str = "samples_in_rows",
    log2_transform: bool = False,
) -> pd.DataFrame:
    """Parse a CSV/TSV expression matrix into samples x features numeric values."""
    if orientation not in {"samples_in_rows", "samples_in_columns"}:
        raise CustomDataError(f"Unknown orientation: {orientation!r}")
    table = _decode_table(data, filename, index_col=0)
    if table.shape[0] < 2 or table.shape[1] < 2:
        raise CustomDataError("Expression matrix must have at least two samples and two features")
    if orientation == "samples_in_columns":
        table = table.T

    table.index = pd.Index([str(x).strip() for x in table.index], name="sample_id")
    table.columns = [str(x).strip() for x in table.columns]
    if (table.index == "").any():
        raise CustomDataError("Every sample identifier must be non-empty")
    if any(c == "" for c in table.columns):
        raise CustomDataError("Every feature identifier must be non-empty")
    if table.index.duplicated().any():
        dups = table.index[table.index.duplicated()].unique().tolist()[:5]
        raise CustomDataError(f"Duplicate sample identifiers: {dups}")
    if table.columns.duplicated().any():
        dups = table.columns[table.columns.duplicated()].unique().tolist()[:5]
        raise CustomDataError(f"Duplicate feature identifiers: {dups}")

    numeric = table.apply(pd.to_numeric, errors="coerce")
    missing_n = int(numeric.isna().sum().sum())
    if missing_n:
        raise CustomDataError(
            f"Expression matrix must be fully numeric with no missing values; {missing_n} cell(s) "
            "were blank, non-numeric, or unparsable."
        )
    values = numeric.to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise CustomDataError("Expression matrix contains NaN or infinite values")
    if log2_transform:
        if float(values.min()) < 0:
            raise CustomDataError("Cannot log2-transform negative expression values; deselect the transform.")
        values = np.log2(values + 1.0)
    return pd.DataFrame(values.astype(np.float32), index=table.index, columns=table.columns)


def _canonical_column(label: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(label).strip().lower()).strip("_")


def _parse_label(value: Any) -> int:
    text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    tumor_tokens = {
        "1", "tumor", "tumour", "cancer", "case", "cases", "disease", "malignant",
        "positive", "t", "yes", "true",
    }
    normal_tokens = {
        "0", "normal", "normal_adjacent", "adjacent_normal", "healthy", "control",
        "controls", "benign", "negative", "n", "no", "false", "non_tumor", "nontumor",
    }
    if text in tumor_tokens:
        return 1
    if text in normal_tokens:
        return 0
    if "normal" in text or "adjacent" in text or "healthy" in text or "benign" in text:
        return 0
    if "tumor" in text or "tumour" in text or "cancer" in text or "malignant" in text:
        return 1
    raise CustomDataError(
        f"Unrecognized label {value!r}. Use tumor/cancer/1 or normal/control/0 (case-insensitive)."
    )


def load_metadata_bytes(data: bytes, filename: str) -> pd.DataFrame:
    """Parse sample metadata into a validated sample-indexed table.

    Required columns (case/spacing/punctuation-insensitive): sample_id and label.
    Optional: patient_id, title. If patient_id is absent, each sample is its own
    group and the validation is unpaired.
    """
    raw = _decode_table(data, filename, index_col=None)
    canonical_to_actual: dict[str, str] = {}
    for col in raw.columns:
        canonical_to_actual.setdefault(_canonical_column(col), col)

    def pick(candidates: tuple[str, ...], required: bool, pretty: str) -> str | None:
        for candidate in candidates:
            if candidate in canonical_to_actual:
                return canonical_to_actual[candidate]
        if required:
            raise CustomDataError(
                f"Metadata is missing the {pretty} column. "
                f"Found columns: {list(map(str, raw.columns))}"
            )
        return None

    sample_col = pick(("sample_id", "sampleid", "sample", "id", "gsm", "geo_accession", "sample_name"), True, "sample_id")
    label_col = pick(("label", "class", "group", "condition", "diagnosis", "tissue", "status", "target"), True, "label")
    patient_col = pick(("patient_id", "patient", "patientid", "subject_id", "subject", "donor_id", "donor"), False, "patient_id")
    title_col = pick(("title", "sample_title"), False, "title")

    sample_ids = raw[sample_col].fillna("").astype(str).str.strip()
    if (sample_ids == "").any() or sample_ids.isin(["nan", "None"]).any():
        raise CustomDataError("Metadata has a blank sample_id")
    if sample_ids.duplicated().any():
        dups = sample_ids[sample_ids.duplicated()].unique().tolist()[:5]
        raise CustomDataError(f"Metadata has duplicate sample_id values: {dups}")
    labels = raw[label_col].map(_parse_label).astype(int)
    patient_ids = raw[patient_col].fillna("").astype(str).str.strip() if patient_col else sample_ids.copy()
    blank_patient = patient_ids.isin(["", "nan", "None", "NaN"])
    patient_ids = patient_ids.where(~blank_patient, sample_ids)
    titles = raw[title_col].fillna("").astype(str).str.strip() if title_col else sample_ids.copy()

    meta = pd.DataFrame(
        {
            "sample_id": sample_ids.to_numpy(),
            "title": titles.to_numpy(),
            "label": labels.to_numpy(),
            "label_name": np.where(labels.to_numpy() == 1, "tumor", "normal"),
            "patient_id": patient_ids.to_numpy(),
            "group_id": "CUSTOM::" + patient_ids.to_numpy(),
            "tissue_description": np.where(labels.to_numpy() == 1, "tumor", "normal"),
            "is_technical_replicate": False,
        },
        index=pd.Index(sample_ids.to_numpy(), name="sample_id"),
    )
    return meta


def _build_annotation(
    columns: list[str],
    feature_type: str,
    gpl570_annotation: pd.DataFrame | None,
) -> tuple[pd.DataFrame, dict[str, int], str, str]:
    if feature_type not in {"auto", "gene_symbol", "gpl570_probe"}:
        raise CustomDataError(f"Unknown feature_type: {feature_type!r}")

    probe_map: dict[str, str] = {}
    if gpl570_annotation is not None and {"probe_id", "symbol"}.issubset(gpl570_annotation.columns):
        probe_map = dict(
            zip(
                gpl570_annotation["probe_id"].astype(str),
                gpl570_annotation["symbol"].astype(str),
                strict=True,
            )
        )
    overlap = sum(col in probe_map for col in columns)
    if feature_type == "auto":
        chosen = "gpl570_probe" if columns and overlap / len(columns) >= 0.5 else "gene_symbol"
    else:
        chosen = feature_type

    if chosen == "gpl570_probe":
        if not probe_map:
            raise CustomDataError(
                "GPL570 probe mapping is unavailable in this session; choose gene symbols or use cached GEO data."
            )
        if overlap == 0:
            raise CustomDataError(
                "No uploaded feature columns matched cached GPL570 probe IDs. "
                "If columns are gene symbols, select that feature type explicitly."
            )
        annotation = pd.DataFrame(
            {"probe_id": [c for c in columns if c in probe_map], "symbol": [probe_map[c] for c in columns if c in probe_map]}
        ).drop_duplicates("probe_id").reset_index(drop=True)
        unknown = len(columns) - len(annotation)
        stats = {
            "total_rows": len(columns),
            "blank_symbol": int(unknown),
            "multi_symbol": 0,
            "usable_probe_rows": int(len(annotation)),
            "unique_usable_symbols": int(annotation["symbol"].nunique()),
        }
        mode = "GPL570 probes mapped through cached single-symbol annotation"
        note = f"{unknown} uploaded feature column(s) had no usable cached GPL570 mapping and were excluded from the model."
    else:
        # Treat column labels as gene symbols. Multi-symbol/blank labels are not
        # unambiguous genes and are excluded, mirroring the GPL570 policy.
        blank = [c for c in columns if not c.strip()]
        multi = [c for c in columns if "///" in c]
        valid = [c for c in columns if c.strip() and "///" not in c]
        upper = pd.Series(valid).str.upper()
        if upper.duplicated().any():
            dups = sorted(set(upper[upper.duplicated()].tolist()))[:5]
            raise CustomDataError(f"Duplicate gene symbols after case normalization: {dups}")
        annotation = pd.DataFrame({"probe_id": valid, "symbol": valid})
        stats = {
            "total_rows": len(columns),
            "blank_symbol": len(blank),
            "multi_symbol": len(multi),
            "usable_probe_rows": len(valid),
            "unique_usable_symbols": int(annotation["symbol"].nunique()),
        }
        mode = "gene symbols as features (direct one-to-one mapping)"
        note = "Feature names are treated as gene symbols; verify that your expression table is gene-level, not probe-level."
    return annotation, stats, mode, note


def build_dataset_from_frames(
    expression: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    feature_type: str = "auto",
    gpl570_annotation: pd.DataFrame | None = None,
    title: str = "Uploaded expression dataset",
    source_filename: str = "",
) -> Dataset:
    """Assemble a validated Dataset from numeric expression and metadata frames."""
    if not isinstance(expression, pd.DataFrame) or not isinstance(metadata, pd.DataFrame):
        raise CustomDataError("expression and metadata must be pandas DataFrames")
    required_meta = {"label", "label_name", "patient_id", "group_id", "title"}
    if not required_meta.issubset(metadata.columns):
        raise CustomDataError("metadata must be normalized with load_metadata_bytes first")
    missing_ids = [s for s in expression.index if s not in metadata.index]
    if missing_ids:
        raise CustomDataError(
            f"Metadata is missing {len(missing_ids)} expression sample(s), e.g. {missing_ids[:5]}"
        )
    meta = metadata.reindex(expression.index).copy()
    meta = meta.drop(columns=["sample_id"], errors="ignore")
    if meta.isna().any().any():
        raise CustomDataError("Metadata alignment to expression samples produced missing values")
    annotation, stats, mode, note = _build_annotation(
        [str(c) for c in expression.columns], feature_type, gpl570_annotation
    )
    if annotation.empty:
        raise CustomDataError("No uploaded features could be mapped to usable gene symbols")
    expression = expression.copy()
    expression.index.name = "sample_id"
    ds = Dataset(
        accession="CUSTOM_UPLOAD",
        title=title or "Uploaded expression dataset",
        platform=f"uploaded gene-level matrix — {mode}",
        expression=expression.astype(np.float32),
        annotation=annotation,
        samples=meta,
        annotation_stats=stats,
        source_note=(
            f"Uploaded local dataset ({source_filename or 'upload'}). "
            f"{note} Values must be pre-normalized for the modeling question; the app does not replace a proper "
            "GEO/Bioconductor normalization pipeline. Stored in this browser session only."
        ),
        kind="custom",
    )
    return ds


def build_uploaded_dataset(
    expression_bytes: bytes,
    expression_filename: str,
    metadata_bytes: bytes,
    metadata_filename: str,
    *,
    orientation: str = "samples_in_rows",
    feature_type: str = "auto",
    log2_transform: bool = False,
    gpl570_annotation: pd.DataFrame | None = None,
    title: str = "Uploaded expression dataset",
) -> Dataset:
    """Full upload path: parse, map features, align labels, and validate."""
    expression = load_expression_bytes(
        expression_bytes,
        expression_filename,
        orientation=orientation,
        log2_transform=log2_transform,
    )
    metadata = load_metadata_bytes(metadata_bytes, metadata_filename)
    ds = build_dataset_from_frames(
        expression,
        metadata,
        feature_type=feature_type,
        gpl570_annotation=gpl570_annotation,
        title=title,
        source_filename=expression_filename,
    )
    validate_experiment_dataset(ds)
    return ds


def validate_experiment_dataset(dataset: Dataset) -> None:
    """Check that a custom dataset supports the intended grouped evaluation."""
    if dataset.n_genes_usable < MIN_USABLE_GENES:
        raise CustomDataError(
            f"Need at least {MIN_USABLE_GENES} usable genes; found {dataset.n_genes_usable}. "
            "For GPL570 probe data, confirm probe IDs and mapping."
        )
    labels = dataset.samples["label"].astype(int)
    if set(labels.unique()) != {0, 1}:
        raise CustomDataError("Both classes are required: at least one normal/control and one tumor/cancer sample")
    counts = labels.value_counts().to_dict()
    if min(counts[0], counts[1]) < 4:
        raise CustomDataError(
            f"Need at least 4 samples per class; found normal={counts[0]}, tumor={counts[1]}"
        )
    groups = dataset.samples.groupby("label")["patient_id"].nunique().to_dict()
    if min(groups.get(0, 0), groups.get(1, 0)) < MIN_PATIENTS_PER_CLASS:
        raise CustomDataError(
            f"Need at least {MIN_PATIENTS_PER_CLASS} distinct patient_id groups per class for reliable "
            f"patient-grouped 5-fold CV (found normal={groups.get(0, 0)}, tumor={groups.get(1, 0)}). "
            "If patient_id is missing, each sample is used as its own group."
        )
    if not np.isfinite(dataset.expression.to_numpy(dtype=np.float64)).all():
        raise CustomDataError("Expression values contain non-finite numbers")


def template_files() -> dict[str, bytes]:
    """Return small, valid CSV templates for upload (12 simulated patients, 40 genes)."""
    ds = make_synthetic_dataset(
        n_patients=12,
        n_genes=40,
        n_signal_genes=8,
        signal_strength=1.8,
        noise_sd=0.35,
        seed=123,
    )
    expr_csv = ds.expression.rename_axis("sample_id").to_csv(float_format="%.4f").encode("utf-8")
    meta = ds.samples.reset_index()[["sample_id", "title", "label", "patient_id"]].copy()
    meta["label"] = np.where(meta["label"] == 1, "tumor", "normal")
    meta_csv = meta.to_csv(index=False).encode("utf-8")
    return {
        "expression_template.csv": expr_csv,
        "metadata_template.csv": meta_csv,
    }
