"""SHAP-based model explanations for fitted linear and tree pipelines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from .modeling import get_panel_inputs


@dataclass
class ShapResult:
    """Positive-class SHAP contributions aligned to original log2 gene values."""

    values: np.ndarray
    base_value: float
    feature_names: list[str]
    original_features: pd.DataFrame
    transformed_features: np.ndarray
    sample_ids: list[str]
    scale: str

    @property
    def mean_abs(self) -> pd.DataFrame:
        return (
            pd.DataFrame(
                {
                    "gene": self.feature_names,
                    "mean_abs_shap": np.mean(np.abs(self.values), axis=0),
                }
            )
            .sort_values(["mean_abs_shap", "gene"], ascending=[False, True], kind="mergesort")
            .reset_index(drop=True)
        )


def compute_shap(pipe: Any, X: pd.DataFrame) -> ShapResult:
    """Compute SHAP values for the final fitted model on supplied primary samples.

    Linear contributions are additive log-odds values; random-forest TreeExplainer
    contributions are on the probability scale for the positive (tumor) class.
    The explanation matrix has shape n_samples x n_panel.
    """
    import shap

    names, original, transformed = get_panel_inputs(pipe, X)
    if "rank" in pipe.named_steps:
        clf = pipe.named_steps["clf"]
        explainer = shap.TreeExplainer(clf)
        raw = np.asarray(explainer.shap_values(transformed))
        expected = np.asarray(explainer.expected_value, dtype=float)
        if raw.ndim == 3:
            values = raw[:, :, 1]
            base = float(expected[1]) if expected.ndim > 0 else float(expected)
        else:
            values = raw
            base = float(expected.reshape(-1)[-1])
        scale = "probability-scale contribution (TreeExplainer)"
    else:
        clf = pipe.named_steps["clf"]
        masker = shap.maskers.Independent(transformed, max_samples=transformed.shape[0])
        explainer = shap.LinearExplainer(clf, masker)
        raw = np.asarray(explainer.shap_values(transformed))
        values = raw[:, :, 1] if raw.ndim == 3 else raw
        base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
        scale = "log-odds contribution (LinearExplainer)"

    values = np.asarray(values, dtype=float)
    if values.shape != transformed.shape:
        raise RuntimeError(f"Unexpected SHAP shape {values.shape}; expected {transformed.shape}")
    return ShapResult(
        values=values,
        base_value=base,
        feature_names=names,
        original_features=original.reset_index(drop=True),
        transformed_features=transformed,
        sample_ids=[str(x) for x in X.index],
        scale=scale,
    )


def _finish_figure():
    import matplotlib.pyplot as plt

    fig = plt.gcf()
    fig.tight_layout()
    return fig


def summary_figure(result: ShapResult, *, plot_type: Literal["dot", "bar"] = "dot"):
    """Return a matplotlib SHAP summary figure.

    Caller owns the figure and should close it after rendering.
    """
    import matplotlib.pyplot as plt
    import shap

    plt.figure()
    shap.summary_plot(
        result.values,
        features=result.original_features,
        feature_names=result.feature_names,
        plot_type=plot_type,
        max_display=len(result.feature_names),
        show=False,
    )
    return _finish_figure()


def waterfall_figure(result: ShapResult, sample_position: int):
    """Return a waterfall figure for one row of ``result``."""
    import matplotlib.pyplot as plt
    import shap

    exp = shap.Explanation(
        values=result.values[sample_position],
        base_values=result.base_value,
        data=result.original_features.iloc[sample_position].to_numpy(dtype=float),
        feature_names=result.feature_names,
    )
    plt.figure()
    shap.plots.waterfall(exp, max_display=len(result.feature_names), show=False)
    return _finish_figure()


def shap_ranking_table(result: ShapResult) -> pd.DataFrame:
    """Mean absolute SHAP value per gene, sorted descending."""
    return result.mean_abs
