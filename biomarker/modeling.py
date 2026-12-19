"""Leakage-safe model comparison, patient-grouped validation, and external transfer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DEFAULT_L1_ALPHA,
    L1_ALPHAS,
    UNIVARIATE_LOGISTIC_ALPHA,
    ExperimentConfig,
)
from .data_loader import Dataset, deduplicate_technical_replicates
from .preprocessing import (
    GeneCollapseTransformer,
    TopVarianceSelector,
    TreeImportanceSelector,
)


@dataclass
class EvaluationResult:
    """Complete result of a nested patient-grouped experiment."""

    config: dict[str, Any]
    oof: pd.DataFrame
    fold_metrics: pd.DataFrame
    pooled_metrics: dict[str, float]
    ci: dict[str, tuple[float, float]]
    tuning: pd.DataFrame
    final_pipeline: Any
    panel: pd.DataFrame
    elapsed_seconds: float


def build_model_pipeline(
    config: ExperimentConfig,
    gene_map: dict[str, str],
    *,
    alpha: float | None = None,
) -> Pipeline:
    """Build an unfitted Pipeline whose every preprocessing choice is fold-fitted."""
    collapse = GeneCollapseTransformer(gene_map)
    variance = TopVarianceSelector(k=config.top_variance)
    common = [("collapse", collapse), ("variance", variance)]

    if config.method == "l1_logistic":
        chosen_alpha = DEFAULT_L1_ALPHA if alpha is None else float(alpha)
        clf = LogisticRegression(
            alpha=chosen_alpha,
            l1_ratio=1.0,
            solver="newton-cd",
            max_iter=5000,
            random_state=config.random_state,
        )
        return Pipeline(common + [("scale", StandardScaler()), ("clf", clf)])

    if config.method == "univariate_logistic":
        select = SelectKBest(score_func=f_classif, k=config.panel_size)
        clf = LogisticRegression(
            alpha=UNIVARIATE_LOGISTIC_ALPHA,
            l1_ratio=0.0,
            solver="lbfgs",
            max_iter=5000,
            random_state=config.random_state,
        )
        return Pipeline(
            common
            + [("select", select), ("scale", StandardScaler()), ("clf", clf)]
        )

    if config.method == "random_forest":
        ranker = TreeImportanceSelector(
            k=config.panel_size,
            n_estimators=config.rank_n_estimators,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )
        clf = RandomForestClassifier(
            n_estimators=config.n_estimators,
            max_features="sqrt",
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )
        return Pipeline(common + [("rank", ranker), ("clf", clf)])

    raise ValueError(f"Unknown method: {config.method!r}")


def _variance_gene_names(pipe: Pipeline) -> list[str]:
    all_genes = list(pipe.named_steps["collapse"].genes_)
    indices = pipe.named_steps["variance"].selected_indices_
    return [all_genes[int(i)] for i in indices]


def extract_panel(pipe: Pipeline, method: str) -> pd.DataFrame:
    """Return the fitted model's actual panel as a ranked table."""
    var_genes = _variance_gene_names(pipe)
    clf = pipe.named_steps["clf"]

    if method in ("l1_logistic", "univariate_logistic"):
        coef = np.asarray(clf.coef_[0], dtype=float)
        if method == "l1_logistic":
            mask = np.abs(coef) > 1e-10
            genes = [g for g, keep in zip(var_genes, mask, strict=True) if keep]
            signed = coef[mask]
            weight_type = "L1 log-odds coefficient"
        else:
            mask = pipe.named_steps["select"].get_support()
            genes = [g for g, keep in zip(var_genes, mask, strict=True) if keep]
            signed = coef  # aligned with the selected genes in matrix order
            weight_type = "logistic log-odds coefficient"
        importance = np.abs(signed)
        direction = ["higher in tumor" if x > 0 else "lower in tumor" for x in signed]
        panel = pd.DataFrame(
            {
                "gene": genes,
                "signed_weight": signed,
                "importance": importance,
                "direction": direction,
                "weight_type": weight_type,
            }
        )
    elif method == "random_forest":
        ranker = pipe.named_steps["rank"]
        indices = np.asarray(ranker.selected_indices_, dtype=int)
        genes = [var_genes[int(i)] for i in indices]
        importance = np.asarray(clf.feature_importances_, dtype=float)
        if len(genes) != len(importance):
            raise RuntimeError("Random-forest panel features and importances are misaligned")
        panel = pd.DataFrame(
            {
                "gene": genes,
                "signed_weight": np.nan,
                "importance": importance,
                "direction": "nonlinear (tree importance)",
                "weight_type": "random forest impurity importance",
            }
        )
    else:
        raise ValueError(f"Unknown method: {method!r}")

    if panel.empty:
        raise RuntimeError("The fitted model selected no genes")
    panel = panel.sort_values(["importance", "gene"], ascending=[False, True], kind="mergesort")
    panel = panel.reset_index(drop=True)
    panel.insert(0, "rank", np.arange(1, len(panel) + 1))
    return panel


def get_panel_inputs(pipe: Pipeline, X: pd.DataFrame) -> tuple[list[str], pd.DataFrame, np.ndarray]:
    """Transform samples to the final model's panel input space.

    Returns (gene names in model order, original log2 expression for those genes,
    transformed model input). Linear models receive scaled values; the tree model
    receives unscaled selected values.
    """
    # Identify the pipeline variant from its step names.
    if "select" in pipe.named_steps:
        method = "univariate_logistic"
    elif "rank" in pipe.named_steps:
        method = "random_forest"
    else:
        method = "l1_logistic"

    collapsed = pipe.named_steps["collapse"].transform(X)
    candidate = pipe.named_steps["variance"].transform(collapsed)
    var_genes = [str(c) for c in candidate.columns]

    if method == "univariate_logistic":
        mask = pipe.named_steps["select"].get_support()
        original = candidate.iloc[:, np.flatnonzero(mask)]
        transformed = pipe.named_steps["scale"].transform(original.to_numpy(dtype=np.float64))
    elif method == "l1_logistic":
        coef = np.asarray(pipe.named_steps["clf"].coef_[0])
        mask = np.abs(coef) > 1e-10
        original = candidate.iloc[:, np.flatnonzero(mask)]
        transformed = pipe.named_steps["scale"].transform(original.to_numpy(dtype=np.float64))
    elif method == "random_forest":
        original = pipe.named_steps["rank"].transform(candidate)
        transformed = original.to_numpy(dtype=np.float64)
    else:
        raise ValueError(method)

    if isinstance(transformed, pd.DataFrame):
        transformed_array = transformed.to_numpy(dtype=np.float64)
    else:
        transformed_array = np.asarray(transformed, dtype=np.float64)
    return [str(c) for c in original.columns], original, transformed_array


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) else float("nan"),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def cluster_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    *,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    """Patient-cluster bootstrap percentile CIs for AUC and accuracy.

    Resampling whole patients preserves the paired tumor/normal structure and
    the within-patient correlation. Duplicate patients in a bootstrap replicate
    are intentional (standard clustered bootstrap).
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    groups = np.asarray(groups).astype(str)
    unique = np.unique(groups)
    if len(unique) < 2:
        return {"auc_95ci": (float("nan"), float("nan")), "accuracy_95ci": (float("nan"), float("nan"))}
    members = {g: np.flatnonzero(groups == g) for g in unique}
    rng = np.random.default_rng(seed)
    aucs: list[float] = []
    accs: list[float] = []
    for _ in range(int(n_boot)):
        chosen = rng.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([members[g] for g in chosen])
        yt = y_true[idx]
        yp = y_prob[idx]
        if np.unique(yt).size < 2:
            continue
        aucs.append(float(roc_auc_score(yt, yp)))
        accs.append(float(accuracy_score(yt, (yp >= 0.5).astype(int))))
    if not aucs:
        return {"auc_95ci": (float("nan"), float("nan")), "accuracy_95ci": (float("nan"), float("nan"))}
    return {
        "auc_95ci": (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))),
        "accuracy_95ci": (float(np.percentile(accs, 2.5)), float(np.percentile(accs, 97.5))),
    }


def _tune_l1_alpha(
    X: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    config: ExperimentConfig,
    gene_map: dict[str, str],
) -> tuple[float, list[dict[str, float]]]:
    """Choose L1 alpha using an inner patient-grouped CV on supplied training data."""
    inner = StratifiedGroupKFold(
        n_splits=config.inner_splits, shuffle=True, random_state=config.random_state
    )
    rows: list[dict[str, float]] = []
    for alpha in L1_ALPHAS:
        pipe = build_model_pipeline(config, gene_map, alpha=alpha)
        scores = cross_val_score(
            pipe,
            X,
            y,
            groups=groups,
            cv=inner,
            scoring="roc_auc",
            error_score="raise",
            n_jobs=1,
        )
        rows.append(
            {
                "alpha": float(alpha),
                "mean_inner_auc": float(np.mean(scores)),
                "std_inner_auc": float(np.std(scores)),
                "n_inner_folds": int(len(scores)),
            }
        )
    # Prefer higher mean AUC; break ties toward stronger regularization.
    best = max(rows, key=lambda r: (r["mean_inner_auc"], r["alpha"]))
    return float(best["alpha"]), rows


def evaluate_nested(
    dataset: Dataset,
    config: ExperimentConfig,
    *,
    progress: Callable[[str], None] | None = None,
) -> EvaluationResult:
    """Evaluate one complete selection procedure using nested patient-grouped CV.

    Outer folds are never seen during probe collapse, variance filtering,
    univariate selection, forest importance ranking, scaling, or L1 tuning.
    """
    start = time.perf_counter()
    X = dataset.expression
    y = dataset.samples["label"].to_numpy(dtype=int)
    groups = dataset.samples["patient_id"].astype(str).to_numpy()
    gene_map = dataset.gene_map

    outer = StratifiedGroupKFold(
        n_splits=config.n_splits, shuffle=True, random_state=config.random_state
    )
    oof_records: list[dict[str, Any]] = []
    fold_records: list[dict[str, Any]] = []
    tuning_records: list[dict[str, Any]] = []
    splits = list(outer.split(X, y, groups))

    for fold_index, (train_idx, test_idx) in enumerate(splits, start=1):
        if progress:
            progress(f"Outer fold {fold_index}/{len(splits)}")
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        g_train, g_test = groups[train_idx], groups[test_idx]
        if set(g_train) & set(g_test):
            raise RuntimeError("Patient leakage detected between train and test folds")

        if config.method == "l1_logistic":
            best_alpha, rows = _tune_l1_alpha(X_train, y_train, g_train, config, gene_map)
            for row in rows:
                tuning_records.append({"fold": float(fold_index), **row})
            fitted = build_model_pipeline(config, gene_map, alpha=best_alpha).fit(X_train, y_train)
        else:
            best_alpha = float("nan")
            fitted = build_model_pipeline(config, gene_map).fit(X_train, y_train)

        proba = fitted.predict_proba(X_test)[:, 1]
        for pos, row_index in enumerate(test_idx):
            meta = dataset.samples.iloc[row_index]
            oof_records.append(
                {
                    "sample_id": dataset.expression.index[row_index],
                    "title": meta["title"],
                    "patient_id": meta["patient_id"],
                    "label_name": meta["label_name"],
                    "fold": fold_index,
                    "y_true": int(y_test[pos]),
                    "y_prob": float(proba[pos]),
                }
            )
        fold_metrics = binary_metrics(y_test, proba)
        fold_records.append(
            {
                "fold": fold_index,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                "n_train_patients": int(len(set(g_train))),
                "n_test_patients": int(len(set(g_test))),
                "selected_alpha": best_alpha,
                **fold_metrics,
            }
        )

    oof = pd.DataFrame(oof_records).set_index("sample_id").reindex(dataset.expression.index)
    if oof.isna().any().any():
        raise RuntimeError("Out-of-fold predictions do not cover every sample exactly once")
    oof = oof.reset_index()

    pooled = binary_metrics(oof["y_true"].to_numpy(), oof["y_prob"].to_numpy())
    ci = cluster_bootstrap_ci(
        oof["y_true"].to_numpy(),
        oof["y_prob"].to_numpy(),
        oof["patient_id"].astype(str).to_numpy(),
        n_boot=config.n_bootstrap,
        seed=config.random_state,
    )

    final_alpha = float("nan")
    if config.method == "l1_logistic":
        final_alpha, final_rows = _tune_l1_alpha(X, y, groups, config, gene_map)
        for row in final_rows:
            tuning_records.append({"fold": float("nan"), **row})
    final_pipeline = build_model_pipeline(config, gene_map, alpha=final_alpha).fit(X, y)
    panel = extract_panel(final_pipeline, config.method)

    tuning_columns = ["fold", "alpha", "mean_inner_auc", "std_inner_auc", "n_inner_folds"]
    tuning = pd.DataFrame(tuning_records, columns=tuning_columns)
    elapsed = time.perf_counter() - start
    return EvaluationResult(
        config=config.to_dict(),
        oof=oof,
        fold_metrics=pd.DataFrame(fold_records),
        pooled_metrics=pooled,
        ci=ci,
        tuning=tuning,
        final_pipeline=final_pipeline,
        panel=panel,
        elapsed_seconds=float(elapsed),
    )


def evaluate_external_transfer(final_pipeline: Any, external: Dataset) -> dict[str, Any]:
    """Apply a primary-fitted pipeline unchanged to GSE15471.

    This is an exploratory cross-cancer transfer check. Metrics deliberately do
    not include threshold-based accuracy because calibration and prevalence
    differ across these cohorts. Technical replicates are averaged by patient
    and tissue before the primary analysis; all-array AUC is also returned as a
    sensitivity check only.
    """
    dedup_expr, dedup_meta = deduplicate_technical_replicates(external)
    y_dedup = dedup_meta["label"].to_numpy(dtype=int)
    proba_dedup = np.asarray(final_pipeline.predict_proba(dedup_expr)[:, 1], dtype=float)
    y_all = external.samples["label"].to_numpy(dtype=int)
    proba_all = np.asarray(final_pipeline.predict_proba(external.expression)[:, 1], dtype=float)

    predictions = dedup_meta.copy()
    predictions.insert(0, "sample_id", predictions.index.to_numpy())
    predictions["y_prob"] = proba_dedup
    predictions = predictions.reset_index(drop=True)

    return {
        "scope": "exploratory cross-cancer transfer, not same-indication validation",
        "n_arrays_raw": int(external.n_arrays),
        "n_patients": int(external.n_patients),
        "n_raw_per_class": external.class_counts(),
        "n_arrays_after_deduplication": int(len(dedup_expr)),
        "n_dedup_per_class": {
            "normal": int((dedup_meta["label"] == 0).sum()),
            "tumor": int((dedup_meta["label"] == 1).sum()),
        },
        "technical_replicates_removed": int(external.n_arrays - len(dedup_expr)),
        "replicate_patients": sorted(
            external.samples.loc[external.samples["is_technical_replicate"], "patient_id"].unique().tolist()
        ),
        "auc_deduplicated": float(roc_auc_score(y_dedup, proba_dedup)),
        "auc_all_arrays_sensitivity": float(roc_auc_score(y_all, proba_all)),
        "brier_deduplicated": float(brier_score_loss(y_dedup, proba_dedup)),
        "mean_prob_normal": float(proba_dedup[y_dedup == 0].mean()),
        "mean_prob_tumor": float(proba_dedup[y_dedup == 1].mean()),
        "prob_min": float(proba_dedup.min()),
        "prob_max": float(proba_dedup.max()),
        "predictions": predictions,
    }
