from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from biomarker.config import ExperimentConfig
from biomarker.explain import compute_shap, summary_figure, waterfall_figure
from biomarker.modeling import build_model_pipeline, get_panel_inputs


def test_linear_shap_is_additive_and_plots_render(synthetic_dataset):
    cfg = ExperimentConfig(
        method="univariate_logistic",
        panel_size=5,
        top_variance=20,
        random_state=42,
    )
    pipe = build_model_pipeline(cfg, synthetic_dataset.gene_map).fit(
        synthetic_dataset.expression, synthetic_dataset.samples["label"].to_numpy()
    )
    result = compute_shap(pipe, synthetic_dataset.expression)
    assert result.values.shape == (32, 5)
    assert np.isfinite(result.values).all()
    assert result.original_features.shape == (32, 5)
    assert result.sample_ids == synthetic_dataset.expression.index.tolist()
    assert "LinearExplainer" in result.scale
    names, _, transformed = get_panel_inputs(pipe, synthetic_dataset.expression)
    decision = pipe.named_steps["clf"].decision_function(transformed)
    assert np.allclose(result.values.sum(axis=1) + result.base_value, decision, atol=1e-5)
    assert list(result.mean_abs.columns) == ["gene", "mean_abs_shap"]
    assert result.mean_abs["mean_abs_shap"].is_monotonic_decreasing

    fig = summary_figure(result)
    assert len(fig.axes) >= 1
    plt.close(fig)
    fig = waterfall_figure(result, 0)
    assert len(fig.axes) >= 1
    plt.close(fig)


def test_tree_shap_returns_positive_class_matrix(synthetic_dataset):
    cfg = ExperimentConfig(
        method="random_forest",
        panel_size=5,
        top_variance=20,
        n_estimators=8,
        rank_n_estimators=8,
        n_jobs=1,
        random_state=42,
    )
    pipe = build_model_pipeline(cfg, synthetic_dataset.gene_map).fit(
        synthetic_dataset.expression, synthetic_dataset.samples["label"].to_numpy()
    )
    result = compute_shap(pipe, synthetic_dataset.expression)
    assert result.values.shape == (32, 5)
    assert np.isfinite(result.values).all()
    assert "TreeExplainer" in result.scale
    assert 0.0 <= result.base_value <= 1.0
