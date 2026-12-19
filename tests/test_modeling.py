from __future__ import annotations

import numpy as np
import pytest

from biomarker.config import L1_ALPHAS, ExperimentConfig
from biomarker.modeling import (
    binary_metrics,
    cluster_bootstrap_ci,
    evaluate_nested,
    get_panel_inputs,
)


def small_config(method: str) -> ExperimentConfig:
    return ExperimentConfig(
        method=method,
        panel_size=5,
        n_splits=4,
        inner_splits=2,
        random_state=42,
        top_variance=20,
        n_estimators=10,
        rank_n_estimators=10,
        n_jobs=1,
        n_bootstrap=50,
    )


def test_univariate_nested_evaluation_patient_groups_and_exact_panel(synthetic_dataset):
    result = evaluate_nested(synthetic_dataset, small_config("univariate_logistic"))
    oof = result.oof
    assert len(oof) == synthetic_dataset.n_arrays
    assert oof["sample_id"].nunique() == synthetic_dataset.n_arrays
    assert oof["fold"].nunique() == 4
    # A patient's tumor and normal must be in the same held-out fold.
    patient_fold_sizes = oof.groupby("patient_id")["fold"].nunique()
    assert (patient_fold_sizes == 1).all()
    # And held-out patient sets must be disjoint between outer folds.
    fold_patients = [set(part["patient_id"]) for _, part in oof.groupby("fold")]
    for i in range(len(fold_patients)):
        for j in range(i + 1, len(fold_patients)):
            assert fold_patients[i].isdisjoint(fold_patients[j])
    assert len(result.panel) == 5
    assert result.panel["gene"].is_unique
    assert result.pooled_metrics["auc"] > 0.85
    assert result.pooled_metrics["tp"] + result.pooled_metrics["fn"] == 16
    assert result.pooled_metrics["tn"] + result.pooled_metrics["fp"] == 16
    assert result.ci["auc_95ci"][0] <= result.pooled_metrics["auc"] <= result.ci["auc_95ci"][1] + 1e-12
    assert len(result.fold_metrics) == 4
    assert result.fold_metrics["n_test"].sum() == 32
    # The reference-style linear pipeline exposes ORIGINAL and transformed values
    # for exactly the final panel and in the same order as the classifier.
    names, original, transformed = get_panel_inputs(result.final_pipeline, synthetic_dataset.expression)
    assert len(names) == 5
    assert original.shape == transformed.shape == (32, 5)
    assert np.array_equal(np.asarray(names), result.final_pipeline.named_steps["select"].get_feature_names_out())


def test_l1_evaluation_tunes_alpha_only_inside_training_data(synthetic_dataset):
    result = evaluate_nested(synthetic_dataset, small_config("l1_logistic"))
    assert len(result.fold_metrics) == 4
    assert len(result.tuning) == 4 * len(L1_ALPHAS) + len(L1_ALPHAS)
    assert result.tuning["fold"].isna().sum() == len(L1_ALPHAS)  # final refit tuning rows
    assert result.fold_metrics["selected_alpha"].notna().all()
    # L1 does not force k; it reports whatever non-zero coefficients survive.
    assert 1 <= len(result.panel) <= 20
    assert result.panel["importance"].gt(0).all()
    assert result.pooled_metrics["auc"] > 0.75


def test_random_forest_panel_is_really_top_k(synthetic_dataset):
    result = evaluate_nested(synthetic_dataset, small_config("random_forest"))
    assert len(result.panel) == 5
    names, original, transformed = get_panel_inputs(result.final_pipeline, synthetic_dataset.expression)
    assert len(names) == 5
    assert original.shape == transformed.shape == (32, 5)
    assert np.isfinite(transformed).all()


def test_binary_metrics_and_patient_cluster_bootstrap():
    y_true = np.array([0, 1, 0, 1, 0, 1])
    y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.4, 0.6])
    groups = np.array(["P1", "P1", "P2", "P2", "P3", "P3"])
    metrics = binary_metrics(y_true, y_prob)
    assert metrics["auc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["tp"] == 3 and metrics["tn"] == 3 and metrics["fp"] == 0 and metrics["fn"] == 0
    ci = cluster_bootstrap_ci(y_true, y_prob, groups, n_boot=100, seed=1)
    assert ci["auc_95ci"][0] <= 1.0 <= ci["auc_95ci"][1]
    # With only three clusters, the smallest resample still always contains both classes.
    assert np.isfinite(ci["auc_95ci"]).all()
