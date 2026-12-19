"""Local Streamlit demo: an interpretable, leakage-safe biomarker panel finder."""

from __future__ import annotations

import os
import uuid

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve
from sklearn.preprocessing import StandardScaler

from biomarker.annotations import fetch_annotation_bundle
from biomarker.artifacts import load_reference_artifact
from biomarker.config import (
    DEFAULT_CACHE_DIR,
    DEFAULT_ENRICHR_LIBRARIES,
    ENRICHR_LIBRARY_CHOICES,
    METHOD_LABELS,
    PRIMARY_ACCESSION,
    REFERENCE_METHOD,
    REFERENCE_PANEL_SIZE,
    ExperimentConfig,
)
from biomarker.custom_data import (
    CustomDataError,
    build_uploaded_dataset,
    make_synthetic_dataset,
    template_files,
    validate_experiment_dataset,
)
from biomarker.data_loader import Dataset, load_dataset
from biomarker.explain import (
    compute_shap,
    summary_figure,
    waterfall_figure,
)
from biomarker.modeling import EvaluationResult, evaluate_nested
from biomarker.preprocessing import GeneCollapseTransformer, TopVarianceSelector
from biomarker.report import (
    LLMReportError,
    MissingAPIKeyError,
    build_deterministic_report,
    evidence_digest,
    generate_llm_report,
    get_deepseek_settings,
    llm_report_cache_path,
)

st.set_page_config(page_title="Biomarker Panel Finder", page_icon="🧬", layout="wide")

TUMOR_COLOR = "#d1495b"
NORMAL_COLOR = "#2a9d8f"


# ---- cached disk/network operations -------------------------------------------
@st.cache_data(show_spinner=False)
def cached_dataset(accession: str) -> Dataset:
    return load_dataset(accession, DEFAULT_CACHE_DIR, download=False)


@st.cache_data(show_spinner=False)
def cached_reference() -> dict:
    return load_reference_artifact(DEFAULT_CACHE_DIR)


@st.cache_data(show_spinner=False)
def cached_experiment(method: str, panel_size: int, n_bootstrap: int = 1000) -> EvaluationResult:
    ds = load_dataset(PRIMARY_ACCESSION, DEFAULT_CACHE_DIR, download=False)
    cfg = ExperimentConfig(method=method, panel_size=panel_size, n_bootstrap=n_bootstrap)
    return evaluate_nested(ds, cfg)


@st.cache_data(show_spinner=False)
def cached_annotation_bundle(genes: tuple[str, ...], library: str, offline: bool) -> dict:
    return fetch_annotation_bundle(
        list(genes), DEFAULT_CACHE_DIR, libraries=(library,), offline=offline
    )


def _pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def _ci(values: tuple[float, float]) -> str:
    return f"{values[0]:.3f}–{values[1]:.3f}"


def _is_reference_config(result_config: dict) -> bool:
    return bool(
        result_config.get("method") == REFERENCE_METHOD
        and int(result_config.get("panel_size", -1)) == REFERENCE_PANEL_SIZE
        and int(result_config.get("random_state", -1)) == 42
    )


def _dataset_kind(dataset: Dataset) -> str:
    # Older pickled GEO Dataset objects predate the optional kind field.
    return str(getattr(dataset, "kind", "geo"))


def _activate_custom_dataset(dataset: Dataset, source: str) -> None:
    st.session_state["custom_dataset"] = dataset
    st.session_state["custom_dataset_source"] = source
    st.session_state["custom_dataset_token"] = uuid.uuid4().hex
    st.session_state.pop("custom_result", None)
    st.session_state.pop("custom_result_token", None)
    st.session_state.pop("custom_shap", None)
    st.session_state.pop("shap_sample_picker", None)
    st.session_state.pop("explore_k", None)


# ---- plots --------------------------------------------------------------------
def _base_layout(fig: go.Figure, *, height: int = 430, legend: bool = True) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=45, b=20),
        font=dict(family="Arial, sans-serif", color="#22313f"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        showlegend=legend,
    )
    return fig


def class_balance_figure(dataset: Dataset) -> go.Figure:
    counts = dataset.class_counts()
    labels = ["Adjacent normal", "Tumor"] if _dataset_kind(dataset) == "geo" else ["Normal / control", "Tumor / cancer"]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=[counts["normal"], counts["tumor"]],
            marker_color=[NORMAL_COLOR, TUMOR_COLOR],
            text=[counts["normal"], counts["tumor"]],
            textposition="outside",
            width=[0.55, 0.55],
        )
    )
    fig.update_yaxes(title="Arrays", range=[0, max(counts.values()) * 1.2])
    fig.update_xaxes(title=None)
    return _base_layout(fig, height=330, legend=False)


def pca_figure(dataset: Dataset, n_genes: int = 2000) -> tuple[go.Figure, tuple[float, float]]:
    """Label-blind unsupervised PCA for a sanity-check visualisation."""
    collapse = GeneCollapseTransformer(dataset.gene_map)
    genes = TopVarianceSelector(k=n_genes).fit_transform(collapse.fit_transform(dataset.expression))
    scaled = StandardScaler().fit_transform(genes.to_numpy(dtype=np.float64))
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    ratio = (float(pca.explained_variance_ratio_[0]), float(pca.explained_variance_ratio_[1]))
    frame = pd.DataFrame(coords, columns=["PC1", "PC2"], index=dataset.expression.index)
    frame["label_name"] = dataset.samples["label_name"]
    frame["title"] = dataset.samples["title"]
    frame["patient_id"] = dataset.samples["patient_id"]

    fig = go.Figure()
    for label, color, pretty in (("normal", NORMAL_COLOR, "Adjacent normal"), ("tumor", TUMOR_COLOR, "Tumor")):
        part = frame[frame["label_name"] == label]
        fig.add_trace(
            go.Scatter(
                x=part["PC1"],
                y=part["PC2"],
                mode="markers",
                name=pretty,
                marker=dict(size=9, color=color, opacity=0.82, line=dict(width=0.7, color="white")),
                customdata=np.stack([part["title"], part["patient_id"]], axis=-1),
                hovertemplate="%{customdata[0]}<br>Patient %{customdata[1]}<extra></extra>",
            )
        )
    fig.update_xaxes(title=f"PC1 ({100 * ratio[0]:.1f}% variance)")
    fig.update_yaxes(title=f"PC2 ({100 * ratio[1]:.1f}% variance)")
    return _base_layout(fig, height=500), ratio


def roc_figure(result: EvaluationResult) -> go.Figure:
    fpr, tpr, _ = roc_curve(result.oof["y_true"], result.oof["y_prob"])
    auc = result.pooled_metrics["auc"]
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color="#a0aab4", dash="dash"), name="Chance")
    )
    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines+markers",
            name=f"Out-of-fold ROC (AUC {auc:.3f})",
            line=dict(color="#33658a", width=3),
            marker=dict(size=6),
            fill="tozeroy",
            fillcolor="rgba(51,101,138,0.10)",
        )
    )
    fig.update_xaxes(title="False-positive rate", range=[-0.02, 1.02])
    fig.update_yaxes(title="True-positive rate", range=[-0.02, 1.02])
    return _base_layout(fig, height=390)


def confusion_figure(metrics: dict) -> go.Figure:
    z = [[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]]
    text = [[f"{metrics['tn']} TN", f"{metrics['fp']} FP"], [f"{metrics['fn']} FN", f"{metrics['tp']} TP"]]
    fig = go.Figure(
        go.Heatmap(
            z=z,
            x=["Predicted normal", "Predicted tumor"],
            y=["Actual normal", "Actual tumor"],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#f4f7f9"], [1, "#33658a"]],
            showscale=False,
            xgap=3,
            ygap=3,
        )
    )
    fig.update_xaxes(side="bottom")
    fig.update_yaxes(autorange="reversed")
    return _base_layout(fig, height=320, legend=False)


def external_probability_figure(predictions: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for label, color, pretty in (("normal", NORMAL_COLOR, "Normal pancreas"), ("tumor", TUMOR_COLOR, "Pancreatic tumor")):
        part = predictions[predictions["label_name"] == label]
        fig.add_trace(
            go.Box(
                x=part["label_name"],
                y=part["y_prob"],
                name=pretty,
                marker_color=color,
                boxpoints="all",
                jitter=0.35,
                pointpos=0,
                text=part["title"],
                hovertemplate="%{text}<br>Predicted tumor probability=%{y:.3f}<extra></extra>",
            )
        )
    fig.add_hline(y=0.5, line_dash="dash", line_color="#8d99ae", annotation_text="0.5 (not a clinical threshold)")
    fig.update_xaxes(title=None)
    fig.update_yaxes(title="Primary-model predicted tumor probability", range=[-0.03, 1.03])
    fig.update_layout(showlegend=False)
    return _base_layout(fig, height=430, legend=False)


# ---- page header/sidebar ------------------------------------------------------
st.title("🧬 Biomarker Panel Finder")
st.caption(
    "Built-in GSE19804 reference · optional synthetic or uploaded expression data · "
    "patient-grouped, leakage-safe evaluation · local and research-only"
)

try:
    primary = cached_dataset(PRIMARY_ACCESSION)
    artifact = cached_reference()
except Exception as exc:
    st.error(f"The offline cache is not ready: {exc}")
    st.info("While online, run `.venv\\Scripts\\python.exe scripts/prepare_cache.py` and `.venv\\Scripts\\python.exe scripts/build_demo.py`, then reload.")
    st.stop()

reference_eval: EvaluationResult = artifact["evaluation"]
settings = get_deepseek_settings()
default_offline = os.environ.get("BIOMARKER_OFFLINE", "1").strip().lower() not in {"0", "false", "no", "off"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

with st.sidebar:
    st.markdown("### Dataset for analysis")
    source_labels = [
        "Built-in GSE19804 (locked reference)",
        "Synthetic dataset (generated locally)",
        "Upload custom expression + labels",
    ]
    source_keys = ["primary", "synthetic", "upload"]
    source_label = st.radio(
        "Data source",
        source_labels,
        index=0,
        key="dataset_source_label",
        label_visibility="collapsed",
    )
    source_key = source_keys[source_labels.index(source_label)]

    if source_key == "synthetic":
        with st.expander("Synthetic dataset settings", expanded=True):
            n_patients = st.slider("Patients", 8, 200, 60, 2, key="synthetic_patients")
            n_genes = st.slider("Features (genes)", 40, 500, 200, 20, key="synthetic_genes")
            n_signal = st.slider("Planted signal features", 2, 30, 20, 1, key="synthetic_signal")
            strength = st.slider("Signal strength (log2 units)", 0.3, 2.5, 1.1, 0.1, key="synthetic_strength")
            seed = int(st.number_input("Random seed", 0, 100000, 42, 1, key="synthetic_seed"))
            refresh = st.button("Generate / refresh synthetic dataset", key="generate_synthetic")
        if refresh or st.session_state.get("custom_dataset_source") != "synthetic":
            try:
                ds = make_synthetic_dataset(
                    n_patients=int(n_patients),
                    n_genes=int(n_genes),
                    n_signal_genes=int(n_signal),
                    signal_strength=float(strength),
                    seed=int(seed),
                )
                validate_experiment_dataset(ds)
                _activate_custom_dataset(ds, "synthetic")
            except CustomDataError as exc:
                st.error(str(exc))
        st.caption(
            "Simulation-only sanity check. SYN_* features are not biological genes; "
            "there is no MyGene, Enrichr, or DeepSeek claim for synthetic data."
        )

    elif source_key == "upload":
        with st.expander("Upload custom dataset", expanded=True):
            st.caption(
                "Expression: first column = sample identifier; other columns = numeric features "
                "(or transpose orientation below). Metadata: `sample_id`, `label`, optional "
                "`patient_id`, optional `title`. Labels: tumor/cancer/1 vs normal/control/0."
            )
            expr_file = st.file_uploader(
                "Expression matrix (.csv / .tsv, optionally .gz)",
                type=["csv", "tsv", "tab", "txt", "gz"],
                key="upload_expression_file",
            )
            meta_file = st.file_uploader(
                "Sample metadata (.csv / .tsv, optionally .gz)",
                type=["csv", "tsv", "tab", "txt", "gz"],
                key="upload_metadata_file",
            )
            orientation_label = st.selectbox(
                "Matrix orientation",
                [
                    "Samples in rows (first column = sample_id)",
                    "Samples in columns (first column = feature_id)",
                ],
                key="upload_orientation",
            )
            feature_label = st.selectbox(
                "Feature identifiers",
                [
                    "Auto-detect (GPL570 probes vs gene symbols)",
                    "Gene symbols",
                    "GPL570 probe IDs",
                ],
                key="upload_feature_type",
            )
            transform_log2 = st.checkbox(
                "Values are raw positive intensities: apply log2(x + 1)",
                value=False,
                key="upload_log2",
            )
            load_upload = st.button("Load uploaded dataset and run default", key="load_uploaded")
        if load_upload:
            if expr_file is None or meta_file is None:
                st.error("Choose both an expression file and a metadata file first.")
            else:
                try:
                    expr_bytes = expr_file.getvalue()
                    meta_bytes = meta_file.getvalue()
                    if len(expr_bytes) > MAX_UPLOAD_BYTES or len(meta_bytes) > MAX_UPLOAD_BYTES:
                        raise CustomDataError("Each uploaded file must be no larger than 50 MB.")
                    orientation = "samples_in_rows" if orientation_label.startswith("Samples in rows") else "samples_in_columns"
                    feature_map = {
                        "Auto-detect (GPL570 probes vs gene symbols)": "auto",
                        "Gene symbols": "gene_symbol",
                        "GPL570 probe IDs": "gpl570_probe",
                    }
                    ds = build_uploaded_dataset(
                        expr_bytes,
                        expr_file.name,
                        meta_bytes,
                        meta_file.name,
                        orientation=orientation,
                        feature_type=feature_map[feature_label],
                        log2_transform=bool(transform_log2),
                        gpl570_annotation=primary.annotation,
                        title=f"Uploaded: {expr_file.name}",
                    )
                    _activate_custom_dataset(ds, "upload")
                    st.success(
                        f"Loaded {ds.n_arrays} samples × {ds.n_probes} features; "
                        f"{ds.n_patients} patient groups and {ds.n_genes_usable} usable genes."
                    )
                except CustomDataError as exc:
                    st.error(str(exc))
                except Exception as exc:
                    st.error(f"Could not load uploaded dataset ({type(exc).__name__}): {exc}")
        templates = template_files()
        st.download_button(
            "Download expression template CSV",
            data=templates["expression_template.csv"],
            file_name="expression_template.csv",
            mime="text/csv",
            key="download_expression_template",
        )
        st.download_button(
            "Download metadata template CSV",
            data=templates["metadata_template.csv"],
            file_name="metadata_template.csv",
            mime="text/csv",
            key="download_metadata_template",
        )
        st.caption(
            "Templates are a small, valid synthetic example. Replace them with your own normalized "
            "matrix and metadata; expected values are already log2-like unless you select the transform."
        )

    st.divider()
    st.markdown("### Demo controls")
    offline = st.toggle(
        "Cache-only mode (no network)",
        value=default_offline,
        key="offline_mode",
        help="ON reads only the pre-downloaded GEO data and saved annotation/report caches. "
        "Turn OFF only when you want live MyGene.info / Enrichr calls or a live DeepSeek report.",
    )

# Resolve the active dataset/result before the tabs render.
active_is_custom = source_key != "primary"
if not active_is_custom:
    active_dataset: Dataset = primary
    active_eval: EvaluationResult = st.session_state.get("exploratory_result", reference_eval)
    active_is_reference = _is_reference_config(active_eval.config) and "exploratory_result" not in st.session_state
else:
    candidate = st.session_state.get("custom_dataset")
    if candidate is not None and st.session_state.get("custom_dataset_source") == source_key:
        active_dataset = candidate
    else:
        active_dataset = None
    active_is_reference = False
    if active_dataset is None:
        st.info("Use the sidebar to generate a synthetic dataset or upload an expression matrix and metadata.")
        with st.expander("Required upload format", expanded=True):
            st.markdown(
                "- **Expression table:** first column contains sample IDs; every other column is a numeric feature. "
                "The default orientation is samples in rows. TSV/CSV with optional `.gz` is accepted.\n"
                "- **Metadata table:** one row per sample with `sample_id` and `label` columns. "
                "Labels may be tumor/cancer/1 or normal/control/0. Add `patient_id` for paired/repeated samples; "
                "without it, every sample is treated as its own group.\n"
                "- **Features:** gene symbols (recommended) or GPL570 probe IDs mapped through the cached annotation. "
                "Use `log2(x + 1)` only if your values are raw positive intensities.\n"
                "- **Minimum:** at least 20 usable genes, 4 samples per class, and 5 distinct patient groups per class "
                "for 5-fold patient-grouped evaluation."
            )
            st.caption("Download the valid example templates from the sidebar to see the exact format. Uploads stay in this session and never replace the locked GSE19804 reference cache.")
        st.stop()
    token = st.session_state.get("custom_dataset_token")
    if st.session_state.get("custom_result_token") != token:
        with st.spinner("Running the default exploratory patient-grouped evaluation on the new dataset…"):
            auto_config = ExperimentConfig(
                method=REFERENCE_METHOD,
                panel_size=min(REFERENCE_PANEL_SIZE, active_dataset.n_genes_usable),
                n_bootstrap=1000,
            )
            try:
                auto_result = evaluate_nested(active_dataset, auto_config)
            except Exception as exc:
                st.error(f"Default evaluation failed on this dataset: {type(exc).__name__}: {exc}")
                st.stop()
            st.session_state["custom_result"] = auto_result
            st.session_state["custom_result_token"] = token
            st.session_state.pop("custom_shap", None)
    active_eval = st.session_state["custom_result"]

with st.sidebar:
    st.divider()
    st.markdown("**Active model**")
    st.caption(f"{METHOD_LABELS.get(active_eval.config['method'], active_eval.config['method'])}")
    st.caption(
        f"Panel: {len(active_eval.panel)} genes · "
        f"{'locked reference' if active_is_reference else 'exploratory run'}"
    )
    st.caption(
        f"Dataset: {active_dataset.accession} · {active_dataset.n_arrays} samples · "
        f"{active_dataset.n_patients} groups"
    )
    st.divider()
    st.markdown("**DeepSeek report layer**")
    if settings.available:
        st.success(f"Key detected ({settings.key_source})")
    else:
        st.info("No DEEPSEEK_API_KEY detected. Deterministic report and all other features work offline.")
    st.caption(f"Model setting: `{settings.model}`")
    st.caption(f"Base URL: `{settings.base_url}`")
    st.divider()
    st.caption("Research demonstration only — not a diagnostic device or clinical advice.")
    st.caption("The breast-cancer toy dataset is intentionally not used: it is not gene expression.")

tab_data, tab_model, tab_explain, tab_report, tab_validation = st.tabs(
    ["Data", "Model", "Explain", "Biomarker report", "Validation"]
)


# ---- Data tab -----------------------------------------------------------------
with tab_data:
    active_kind = _dataset_kind(active_dataset)
    if active_kind == "geo":
        st.subheader("Primary dataset — GSE19804")
        st.markdown(
            "**A public, paired lung adenocarcinoma/normal cohort.** The title describes non-smoking "
            "female lung cancer in Taiwan; this is a narrow population, not all lung cancer. "
            "The table is already RMA-normalized log2 expression on Affymetrix GPL570."
        )
    elif active_kind == "synthetic":
        st.subheader("Synthetic dataset — local simulation")
        st.warning(
            "This dataset is simulated for testing the workflow. Its SYN_* features are not real genes, "
            "and any high score only checks that the code can recover deliberately planted signal."
        )
        st.caption(active_dataset.source_note)
    else:
        st.subheader("Uploaded dataset — exploratory only")
        st.info(
            "This uploaded dataset exists only in this Streamlit session. It does not replace the locked "
            "GSE19804 reference, its caches, or the GSE15471 transfer results."
        )
        st.caption(f"{active_dataset.title} · {active_dataset.platform}")
        st.caption(active_dataset.source_note)

    c = st.columns(5)
    c[0].metric("Arrays" if active_kind == "geo" else "Samples", f"{active_dataset.n_arrays}")
    c[1].metric("Patients", f"{active_dataset.n_patients}")
    c[2].metric("Tumor / normal", f"{active_dataset.class_counts()['tumor']} / {active_dataset.class_counts()['normal']}")
    c[3].metric("Probe rows" if active_kind == "geo" else "Feature columns", f"{active_dataset.n_probes:,}")
    c[4].metric("Usable genes", f"{active_dataset.n_genes_usable:,}")

    left, right = st.columns([1, 1.65], gap="large")
    with left:
        st.markdown("**Sample balance**")
        st.plotly_chart(class_balance_figure(active_dataset), width="stretch", config={"displayModeBar": False})
        vals = active_dataset.expression.to_numpy()
        if active_kind == "geo":
            st.caption(
                f"Each patient contributes one tumor and one adjacent-normal array. "
                f"Value range: {vals.min():.3f}–{vals.max():.3f} (log2-scale RMA). "
                "No missing expression values."
            )
        else:
            scale_note = "simulated log2-like values" if active_kind == "synthetic" else "uploaded numeric values"
            st.caption(
                f"{active_dataset.n_arrays} samples from {active_dataset.n_patients} patient/sample groups "
                f"({scale_note}). Value range: {vals.min():.3f}–{vals.max():.3f}. No missing values."
            )
    with right:
        st.markdown("**PCA sanity check**")
        fig, ratio = pca_figure(active_dataset)
        st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        st.caption(
            f"Unsupervised, label-blind visualization on top-variance genes; colored by known label only "
            f"after PCA. PC1+PC2 explain {100*(ratio[0]+ratio[1]):.1f}% of variance. This is not a validation metric."
        )

    mapping_title = (
        "Probe-to-gene mapping and sample metadata"
        if active_kind == "geo"
        else "Feature mapping and sample metadata"
    )
    with st.expander(mapping_title):
        stats = active_dataset.annotation_stats
        if active_kind == "geo":
            st.write(
                f"GPL570 family-SOFT annotation: {stats['usable_probe_rows']:,} unambiguous single-symbol probes "
                f"map to {stats['unique_usable_symbols']:,} gene symbols. Excluded: {stats['blank_symbol']:,} "
                f"blank and {stats['multi_symbol']:,} `///` multi-symbol probes. Many genes have several probes; "
                "one is chosen per gene using training-fold mean expression only."
            )
        elif active_kind == "synthetic":
            planted = stats.get("planted_signal_genes", "some")
            st.write(
                f"{stats['usable_probe_rows']:,} simulated features with direct one-to-one identifiers. "
                f"{planted} features carry a deliberately planted tumor/normal effect (alternating sign); "
                "the remaining features are noise. Synthetic identifiers are excluded from biological APIs."
            )
        else:
            st.write(
                f"{stats['total_rows']:,} uploaded feature columns; {stats['usable_probe_rows']:,} mapped "
                f"unambiguously to {stats['unique_usable_symbols']:,} gene symbols. "
                f"{stats['blank_symbol']:,} blank/unmapped and {stats['multi_symbol']:,} `///` multi-symbol "
                "features were excluded from modeling. Probe collapse chooses one training-fold-best probe per gene."
            )
        sample_cols = [
            col
            for col in ["title", "label_name", "patient_id", "is_technical_replicate", "age", "stage"]
            if col in active_dataset.samples.columns
        ]
        st.dataframe(
            active_dataset.samples[sample_cols],
            width="stretch",
            height=280,
        )
    if active_kind == "geo":
        st.info(
            "Why no breast-cancer fallback here? `load_breast_cancer` contains nuclear morphology measurements, "
            "not gene expression. It is useful only as a generic widget smoke test and cannot drive probe mapping, "
            "a gene panel, gene-level SHAP, or the biomarker report."
        )
    else:
        st.info(
            "Custom/synthetic data are exploratory. For real prediction claims, use a pre-specified normalized "
            "cohort and do not choose preprocessing or thresholds using its labels outside the validated folds."
        )


# ---- Model tab ----------------------------------------------------------------
with tab_model:
    st.subheader("Patient-grouped out-of-fold evaluation")
    if active_is_reference:
        st.success(
            "Active result: the locked, pre-specified reference configuration loaded from the offline cache. "
            "No settings were chosen by looking at its scores."
        )
    else:
        if active_is_custom:
            st.warning(
                "Active result: an exploratory evaluation of the currently loaded custom/synthetic dataset. "
                "It is not the locked GSE19804 reference result and is not clinical evidence."
            )
        else:
            st.warning(
                "Active result: an exploratory configuration you ran in this session. Choosing settings after "
                "viewing scores makes these numbers exploratory/optimistic, so they are not the locked project result."
            )
    ev = active_eval
    d = ev.config
    st.caption(
        f"Method: {METHOD_LABELS.get(d['method'], d['method'])} · "
        f"{'L1-selected sparsity' if d['method']=='l1_logistic' else 'panel size k=' + str(d['panel_size'])} · "
        f"outer {d['n_splits']} folds grouped by patient_id ({active_dataset.n_patients} groups)"
    )
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Pooled OOF AUC", f"{ev.pooled_metrics['auc']:.3f}", help=f"ROC AUC of all {active_dataset.n_arrays} out-of-fold predictions pooled; 95% CI is patient-cluster bootstrap.")
    m1.caption(f"95% CI {_ci(ev.ci['auc_95ci'])}")
    m2.metric("Accuracy @ 0.5", _pct(ev.pooled_metrics["accuracy"]))
    m2.caption(f"95% CI {_ci(tuple(100*x for x in ev.ci['accuracy_95ci']))}%")
    m3.metric("Sensitivity", _pct(ev.pooled_metrics["sensitivity"]))
    m4.metric("Specificity", _pct(ev.pooled_metrics["specificity"]))
    m5.metric("Brier score", f"{ev.pooled_metrics['brier']:.3f}", help="Lower is better; probability calibration across the whole cohort.")
    st.caption(
        f"{active_dataset.n_arrays} samples come from {active_dataset.n_patients} patient/sample groups; "
        "the 95% intervals resample whole patient_id groups with replacement. "
        "The confusion matrix uses a fixed 0.5 probability threshold for display only; it was not tuned on test folds. "
        "AUC is the main threshold-free discrimination measure."
    )

    left, right = st.columns([1.1, 1.2])
    with left:
        st.plotly_chart(roc_figure(ev), width="stretch", config={"displayModeBar": False})
    with right:
        st.markdown("**Confusion matrix — pooled out-of-fold predictions**")
        st.plotly_chart(confusion_figure(ev.pooled_metrics), width="stretch", config={"displayModeBar": False})

    st.markdown("**Fold-by-fold metrics**")
    fold_cols = ["fold", "n_train_patients", "n_test_patients", "auc", "accuracy", "sensitivity", "specificity"]
    fold_show = ev.fold_metrics[fold_cols].copy()
    for col in ["auc", "accuracy", "sensitivity", "specificity"]:
        fold_show[col] = fold_show[col].round(3)
    st.dataframe(fold_show, hide_index=True, width="stretch")
    st.caption(
        f"Runtime for this evaluation: {ev.elapsed_seconds:.1f}s. Every fold's training patients are disjoint from its test patients. "
        "No raw data were used to choose a threshold or hyperparameter in the outer score."
    )
    with st.expander(f"Out-of-fold predictions ({len(ev.oof)} rows)"):
        show_oof = ev.oof[["sample_id", "title", "patient_id", "fold", "label_name", "y_true", "y_prob"]].copy()
        show_oof["y_prob"] = show_oof["y_prob"].round(4)
        st.dataframe(show_oof, hide_index=True, width="stretch", height=300)
    if d["method"] == "l1_logistic" and len(ev.tuning):
        with st.expander("Inner-CV L1 tuning trace"):
            st.dataframe(ev.tuning.round(4), hide_index=True, width="stretch")

    st.divider()
    st.markdown("### Run an exploratory configuration")
    st.caption(
        "All choices below are fitted inside each training fold: probe collapse, top-variance filter, "
        "univariate selection / forest importance / L1 tuning, scaling, and classification. "
        "The outer test patients are never seen by those steps."
    )
    label_to_key = {v: k for k, v in METHOD_LABELS.items()}
    labels = list(label_to_key)
    current_label = METHOD_LABELS.get(st.session_state.get("explore_method", d["method"]), labels[0])
    chosen_label = st.selectbox("Method", labels, index=labels.index(current_label) if current_label in labels else 0, key="explore_method")
    chosen_method = label_to_key[chosen_label]
    if chosen_method == "l1_logistic":
        chosen_k = d["panel_size"]
        st.caption(
            "L1 logistic chooses its own sparse panel via inner-CV regularization (alpha = 1/C). "
            "There is no forced k for this method. Alpha candidates: 1, 3, 10, 30."
        )
    else:
        max_k = min(30, active_dataset.n_genes_usable)
        default_k = int(st.session_state.get("explore_k", REFERENCE_PANEL_SIZE))
        default_k = min(max_k, max(5, default_k))
        chosen_k = st.slider(
            "Target panel size (k)",
            5,
            max_k,
            default_k,
            key="explore_k",
            help="This methods selects exactly k genes inside every training fold."
            if chosen_method == "univariate_logistic"
            else "A training-fold ranking forest picks exactly k genes, then a second forest is fitted on only those k.",
        )
    b1, b2 = st.columns([1, 3])
    if b1.button("Run exploratory evaluation", type="primary", key="run_exploratory"):
        with st.spinner("Running nested patient-grouped evaluation…"):
            try:
                if active_is_custom:
                    new_result = evaluate_nested(
                        active_dataset,
                        ExperimentConfig(method=chosen_method, panel_size=int(chosen_k), n_bootstrap=1000),
                    )
                    st.session_state["custom_result"] = new_result
                    st.session_state["custom_result_token"] = st.session_state.get("custom_dataset_token")
                    st.session_state.pop("custom_shap", None)
                else:
                    new_result = cached_experiment(chosen_method, int(chosen_k), 1000)
                    st.session_state["exploratory_result"] = new_result
                    st.session_state.pop("exploratory_shap", None)
                st.rerun()
            except Exception as exc:
                st.error(f"Exploratory run failed: {type(exc).__name__}: {exc}")
    if active_is_custom and st.session_state.get("custom_result") is not None:
        if b2.button("Reset to this dataset's default", key="reset_custom_default"):
            st.session_state.pop("custom_result", None)
            st.session_state.pop("custom_result_token", None)
            st.session_state.pop("custom_shap", None)
            st.rerun()
    elif not active_is_custom and st.session_state.get("exploratory_result") is not None:
        if b2.button("Reset to locked reference", key="reset_reference"):
            st.session_state.pop("exploratory_result", None)
            st.session_state.pop("exploratory_shap", None)
            st.rerun()


# ---- Explain tab --------------------------------------------------------------
with tab_explain:
    st.subheader("What the active model uses — SHAP explanations")
    ev = active_eval
    if active_is_reference:
        shap_result = compute_shap(ev.final_pipeline, active_dataset.expression)
    else:
        shap_state_key = "custom_shap" if active_is_custom else "exploratory_shap"
        shap_result = st.session_state.get(shap_state_key)
        if shap_result is None:
            with st.spinner("Computing SHAP explanations for the exploratory model…"):
                shap_result = compute_shap(ev.final_pipeline, active_dataset.expression)
                st.session_state[shap_state_key] = shap_result
    st.info(
        f"Final fitted model explained on the {active_dataset.n_arrays} samples of the active dataset "
        f"({active_dataset.accession}). Contributions are {shap_result.scale}. "
        "This is a model explanation, not a causal or biological claim; it uses the final refit and is illustrative, "
        "not an extra validation score."
    )
    st.markdown("**SHAP summary — each point is one sample and gene; horizontal position is contribution to the tumor score**")
    fig = summary_figure(shap_result, plot_type="dot")
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)

    st.markdown("**Single-sample explanation**")
    sample_ids = list(shap_result.sample_ids)
    title_lookup = active_dataset.samples["title"].to_dict()
    selected_sample = st.selectbox(
        "Choose a sample",
        options=sample_ids,
        format_func=lambda s: f"{s} — {title_lookup.get(s, '')}",
        key="shap_sample_picker",
    )
    selected_pos = sample_ids.index(selected_sample)
    fig = waterfall_figure(shap_result, selected_pos)
    st.pyplot(fig, clear_figure=True, width="stretch")
    plt.close(fig)

    st.markdown("**Ranked gene panel and mean absolute SHAP**")
    panel_table = ev.panel.merge(shap_result.mean_abs, on="gene", how="left")
    panel_table["mean_abs_shap"] = panel_table["mean_abs_shap"].round(4)
    panel_table["importance"] = panel_table["importance"].round(4)
    panel_table["signed_weight"] = panel_table["signed_weight"].round(4)
    display_cols = ["rank", "gene", "direction", "importance", "signed_weight", "mean_abs_shap", "weight_type"]
    st.dataframe(
        panel_table[display_cols].rename(
            columns={
                "rank": "Rank",
                "gene": "Gene",
                "direction": "Tumor association",
                "importance": "Model importance / |weight|",
                "signed_weight": "Signed log-odds weight",
                "mean_abs_shap": "Mean |SHAP|",
                "weight_type": "Weight type",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "For linear models a positive signed weight means higher standardized expression pushes the prediction toward tumor. "
        "For random forest, direction is not defined and impurity importance is shown instead. "
        "Correlated genes can share SHAP credit unstably; rank is for interpretation, not causal ordering."
    )


# ---- Biomarker report tab -----------------------------------------------------
with tab_report:
    st.subheader("Biological evidence and report")
    genes = active_eval.panel["gene"].tolist()
    st.caption(f"Active panel ({len(genes)} genes): " + ", ".join(genes))
    offline_now = bool(st.session_state.get("offline_mode", default_offline))
    is_synthetic = _dataset_kind(active_dataset) == "synthetic"
    if is_synthetic:
        library = None
        bundle = {"genes": genes, "mygene": [], "enrichr": {}, "synthetic": True}
        st.info(
            "The active panel contains synthetic SYN_G* identifiers, which are not biological genes. "
            "MyGene.info, Enrichr, and the DeepSeek narrative are intentionally disabled so the demo "
            "cannot present simulated features as biology."
        )
        planted = active_dataset.annotation_stats.get("planted_signal_genes", 0)
        planted_names = active_dataset.annotation["symbol"].tolist()[:planted]
        st.markdown("**Simulation truth (for checking the workflow only)**")
        st.write(
            active_dataset.source_note
        )
        st.code(", ".join(planted_names), language=None)
        st.caption(
            "Signal features alternate positive/negative tumor effects. A high predictive score here "
            "only means the pipeline recovered the simulation rule; it says nothing about real biology."
        )
    else:
        library = st.selectbox(
            "Enrichr library",
            ENRICHR_LIBRARY_CHOICES,
            index=0,
            key="enrichr_library",
            help="Library names are pinned explicitly. Offline mode needs a saved result for this panel and library.",
        )
        with st.spinner("Loading cached annotations / querying annotation services if needed…"):
            bundle = cached_annotation_bundle(tuple(genes), library, offline_now)

    if not is_synthetic:
        st.markdown("**MyGene.info gene annotations**")
        rows = []
        for entry in bundle.get("mygene", []):
            hit = entry.get("hit") or {}
            rows.append(
                {
                    "Gene": entry.get("gene"),
                    "Name": hit.get("name") or "—",
                    "Type": hit.get("type_of_gene") or "—",
                    "NCBI Gene ID": hit.get("entrezgene") if hit.get("entrezgene") is not None else "—",
                    "Status": entry.get("status"),
                    "Summary": hit.get("summary") or ("No summary supplied by MyGene.info." if entry.get("status") == "ok" else "—"),
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=300)
        mygene_missing = [r["Gene"] for r in rows if r["Status"] not in ("ok",)]
        if mygene_missing:
            st.warning(
                "No usable cached/live MyGene record for: " + ", ".join(mygene_missing)
                + ". Turn off cache-only mode while online to fetch missing annotations."
            )

    if not is_synthetic:
        st.markdown("**Enrichr over-representation (exploratory)**")
        enrich_result = bundle.get("enrichr", {}).get(library, {"status": "missing"})
        if enrich_result.get("status") == "ok":
            terms = enrich_result.get("terms", [])
            if terms:
                sig = [t for t in terms if isinstance(t.get("adjusted_p_value"), (int, float)) and t["adjusted_p_value"] < 0.05]
                if sig:
                    st.info(f"{len(sig)} term(s) pass adjusted p < 0.05 in this library. Enrichment of a selected predictive panel remains exploratory, not mechanistic proof.")
                else:
                    st.warning("No term passes adjusted p < 0.05. The top-ranked table below is not statistically significant enrichment.")
                display_terms = pd.DataFrame(
                    [
                        {
                            "Rank": t["rank"],
                            "Term": t["term"],
                            "Adjusted p": t["adjusted_p_value"],
                            "p-value": t["p_value"],
                            "Overlap genes": ", ".join(t["overlap_genes"]),
                            "Overlap n": t["overlap_count"],
                            "Combined score": t["combined_score"],
                        }
                        for t in terms[:20]
                    ]
                )
                st.dataframe(display_terms, hide_index=True, width="stretch", height=320)
            else:
                st.write("Enrichr returned no terms for this library.")
            st.caption(
                f"Source: Enrichr `{library}`; cache status: {enrich_result.get('cache_status', 'unknown')}. "
                "Over-representation uses library membership, not measured expression differences; small predictive panels can yield generic terms driven by one or two genes."
            )
        elif enrich_result.get("status") == "missing_cache":
            st.warning(
                f"No offline Enrichr cache exists for this panel/library combination ({library}). "
                "Switch off cache-only mode while online to fetch it, or reset to the locked reference panel."
            )
        else:
            st.error(f"Enrichr result unavailable: {enrich_result.get('error') or enrich_result.get('status')}")
            st.caption("If this is a rate limit, wait briefly and retry when online. Cached reference results are unaffected.")

        st.divider()
        st.markdown("### Downloadable report")
        deterministic = build_deterministic_report(bundle)
        st.download_button(
            "Download deterministic evidence summary (.md)",
            data=deterministic.encode("utf-8"),
            file_name="biomarker_deterministic_report.md",
            mime="text/markdown",
            key="download_deterministic",
        )
        with st.expander("Preview deterministic evidence summary", expanded=False):
            st.markdown(deterministic)

        st.markdown("#### Optional DeepSeek narrative")
        st.caption(
            "Uses the official OpenAI-compatible DeepSeek endpoint with DEEPSEEK_API_KEY, read only from the "
            "process environment or a local .env file (never from code, chat, or the cache). "
            "The prompt supplies only the retrieved MyGene/Enrichr records above. The narrative is generated, research-only, and not clinical advice."
        )
        digest = evidence_digest(bundle)
        cache_path = llm_report_cache_path(genes, digest, DEFAULT_CACHE_DIR)
        cached_llm = None
        if cache_path.exists():
            import json
            cached_llm = json.loads(cache_path.read_text(encoding="utf-8"))
        if cached_llm is not None:
            st.success(
                f"Cached DeepSeek report loaded — model {cached_llm.get('model')}, generated {cached_llm.get('generated_at')}."
            )
            st.caption("Cached provider output is shown as generated. Only retrieved evidence was supplied; check claims against primary sources.")
            st.markdown(cached_llm.get("report_markdown", ""))
            st.download_button(
                "Download DeepSeek report (.md)",
                data=cached_llm.get("report_markdown", "").encode("utf-8"),
                file_name="biomarker_deepseek_report.md",
                mime="text/markdown",
                key="download_cached_llm",
            )
        elif not settings.available:
            st.info(
                "DeepSeek report generation is disabled because DEEPSEEK_API_KEY is not configured. "
                "The deterministic evidence summary and every other part of the app work without it."
            )
        elif offline_now:
            st.info(
                "No cached DeepSeek report exists for this active panel/evidence, and cache-only mode is ON. "
                "Turn it OFF when you want to generate one live; the app will not contact the network in cache-only mode."
            )
        else:
            if st.button("Generate DeepSeek report", key="generate_deepseek"):
                with st.spinner("Requesting a grounded report from DeepSeek…"):
                    try:
                        llm_result = generate_llm_report(bundle, DEFAULT_CACHE_DIR, settings=settings)
                        st.success(
                            f"Generated with {llm_result.get('model')} ({llm_result.get('usage', {})}). "
                            "The report is cached for offline reuse with this exact panel and evidence."
                        )
                        st.markdown(llm_result.get("report_markdown", ""))
                        st.download_button(
                            "Download DeepSeek report (.md)",
                            data=llm_result.get("report_markdown", "").encode("utf-8"),
                            file_name="biomarker_deepseek_report.md",
                            mime="text/markdown",
                            key="download_new_llm",
                        )
                    except MissingAPIKeyError as exc:
                        st.error(str(exc))
                    except LLMReportError as exc:
                        st.error(str(exc))


# ---- Validation tab -----------------------------------------------------------
with tab_validation:
    st.subheader("Validation: an honest stress test")
    ext = artifact["external"]
    st.warning(
        "This is exploratory cross-cancer transfer to pancreatic ductal adenocarcinoma (GSE15471), "
        "not same-indication validation of a lung biomarker. The primary GSE19804 model, probe mapping, "
        "scaler, and panel were frozen and applied unchanged to GSE15471."
    )
    if active_is_custom:
        st.info(
            "You are analyzing a custom or synthetic dataset. The results below remain the untouched "
            "GSE19804 reference transfer and do not validate your custom-dataset model."
        )
    if not active_is_reference:
        st.caption("The external numbers below belong to the locked reference model, not your current exploratory configuration.")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("External arrays / patients", f"{ext['n_arrays_raw']} / {ext['n_patients']}")
    k2.metric("After replicate averaging", f"{ext['n_arrays_after_deduplication']} rows")
    k3.metric("Cross-cancer AUC", f"{ext['auc_deduplicated']:.3f}")
    k4.metric("All-array sensitivity AUC", f"{ext['auc_all_arrays_sensitivity']:.3f}")
    st.caption(
        f"Technical replicate arrays: {ext['technical_replicates_removed']} removed by averaging within each "
        f"patient/tissue (patients {', '.join(map(str, ext['replicate_patients']))}). "
        "The primary AUC is on 72 deduplicated rows; all-array AUC is a sensitivity check only."
    )
    st.plotly_chart(external_probability_figure(ext["predictions"]), width="stretch", config={"displayModeBar": False})
    st.markdown(
        "- **No threshold-based external accuracy or confusion matrix is reported.** Cohort-specific calibration, "
        "prevalence, and tissue composition differ; an AUC can survive a shift while a probability threshold does not.\n"
        f"- Mean predicted tumor probability: normal pancreas {ext['mean_prob_normal']:.3f}, "
        f"pancreatic tumor {ext['mean_prob_tumor']:.3f}; Brier score {ext['brier_deduplicated']:.3f}.\n"
        "- GSE15471's series description notes a quality-control exclusion for one patient pair, while making "
        "all 36 patients available in the deposited matrix without a clear QC flag. Treat this transfer as "
        "hypothesis-generating; a same-indication, independently sampled lung cohort is still needed for external validation."
    )
    with st.expander("Deduplicated external predictions"):
        show_ext = ext["predictions"][["sample_id", "title", "patient_id", "label_name", "n_arrays", "y_prob"]].copy()
        show_ext["y_prob"] = show_ext["y_prob"].round(4)
        st.dataframe(show_ext, hide_index=True, width="stretch", height=300)
