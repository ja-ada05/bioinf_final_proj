"""Leakage-safe, fold-fitted preprocessing for probe-level expression matrices.

Every data-dependent operation here learns its parameters in ``fit`` and applies
them unchanged in ``transform``. The transformers therefore live inside the
scikit-learn Pipeline and are fitted using training folds only.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.utils.validation import check_is_fitted


def _as_frame(values: Any, feature_names: list[str] | None = None, index: Any = None) -> pd.DataFrame:
    if isinstance(values, pd.DataFrame):
        return values.copy()
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("Expected a two-dimensional feature matrix")
    if feature_names is None:
        feature_names = [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=feature_names, index=index)


class GeneCollapseTransformer(BaseEstimator, TransformerMixin):
    """Select one probe per gene using training-fold mean expression only.

    Parameters
    ----------
    gene_map:
        Mapping of unambiguous single-symbol probe IDs to gene symbols. Probes
        with blank or multi-symbol annotations are intentionally absent.
    """

    def __init__(self, gene_map: dict[str, str]):
        self.gene_map = gene_map

    def fit(self, X: Any, y: Any = None) -> "GeneCollapseTransformer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("GeneCollapseTransformer requires a pandas DataFrame of probes")
        available = [p for p in X.columns if p in self.gene_map]
        if not available:
            raise ValueError("None of the expression probes have a usable single-symbol mapping")
        symbols = np.asarray([self.gene_map[p] for p in available], dtype=object)
        # Training-fold means only: no held-out sample contributes to probe choice.
        means = X.loc[:, available].mean(axis=0).to_numpy(dtype=np.float64)
        ranking = (
            pd.DataFrame({"probe": available, "symbol": symbols, "mean": means})
            .sort_values(["symbol", "mean", "probe"], ascending=[True, False, True], kind="mergesort")
            .drop_duplicates("symbol", keep="first")
            .sort_values("symbol", kind="mergesort")
            .reset_index(drop=True)
        )
        self.selected_probes_ = ranking["probe"].tolist()
        self.genes_ = ranking["symbol"].tolist()
        self.n_features_in_ = len(X.columns)
        self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        check_is_fitted(self, attributes=["selected_probes_", "genes_"])
        if isinstance(X, pd.DataFrame):
            missing = [p for p in self.selected_probes_ if p not in X.columns]
            if missing:
                raise ValueError(f"Input is missing {len(missing)} training-selected probes, e.g. {missing[:3]}")
            values = X.loc[:, self.selected_probes_].to_numpy(dtype=np.float32, copy=True)
            return pd.DataFrame(values, columns=self.genes_, index=X.index)
        arr = np.asarray(X)
        lookup = {p: i for i, p in enumerate(self.feature_names_in_)}
        try:
            idx = [lookup[p] for p in self.selected_probes_]
        except KeyError as exc:
            raise ValueError("Array input lacks the training probe IDs; pass a DataFrame") from exc
        return pd.DataFrame(arr[:, idx], columns=self.genes_)

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, attributes=["genes_"])
        return np.asarray(self.genes_, dtype=object)


class TopVarianceSelector(BaseEstimator, TransformerMixin):
    """Keep the k genes with largest variance in the training fold."""

    def __init__(self, k: int = 5000):
        self.k = k

    def fit(self, X: Any, y: Any = None) -> "TopVarianceSelector":
        frame = _as_frame(X)
        arr = frame.to_numpy(dtype=np.float64)
        variances = np.var(arr, axis=0, ddof=0)
        k_eff = min(int(self.k), arr.shape[1])
        if k_eff < 1:
            raise ValueError("No features available for variance selection")
        # Stable descending sort; ties retain original annotation order.
        self.selected_indices_ = np.argsort(-variances, kind="stable")[:k_eff]
        self.selected_features_ = [str(c) for c in frame.columns[self.selected_indices_]]
        self.n_features_in_ = arr.shape[1]
        if all(isinstance(c, str) for c in frame.columns):
            self.feature_names_in_ = np.asarray([str(c) for c in frame.columns], dtype=object)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        check_is_fitted(self, attributes=["selected_indices_", "selected_features_"])
        frame = _as_frame(X)
        return pd.DataFrame(
            frame.iloc[:, self.selected_indices_].to_numpy(copy=True),
            columns=self.selected_features_,
            index=frame.index,
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, attributes=["selected_features_"])
        return np.asarray(self.selected_features_, dtype=object)


class TreeImportanceSelector(BaseEstimator, TransformerMixin):
    """Rank genes by a training-fold random forest, then keep exactly k genes.

    A second random forest in the Pipeline is fitted to only these k genes, so
    the evaluated classifier genuinely uses the displayed panel rather than the
    full candidate set.
    """

    def __init__(
        self,
        k: int = 15,
        n_estimators: int = 200,
        random_state: int = 42,
        n_jobs: int = 1,
    ):
        self.k = k
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X: Any, y: Any) -> "TreeImportanceSelector":
        frame = _as_frame(X)
        arr = frame.to_numpy(dtype=np.float32)
        k_eff = min(int(self.k), arr.shape[1])
        self.ranker_ = RandomForestClassifier(
            n_estimators=int(self.n_estimators),
            max_features="sqrt",
            random_state=int(self.random_state),
            n_jobs=int(self.n_jobs),
        )
        self.ranker_.fit(arr, y)
        importance = np.asarray(self.ranker_.feature_importances_, dtype=np.float64)
        self.selected_indices_ = np.argsort(-importance, kind="stable")[:k_eff]
        self.selected_features_ = [str(c) for c in frame.columns[self.selected_indices_]]
        self.ranked_importances_ = importance[self.selected_indices_]
        self.n_features_in_ = arr.shape[1]
        if all(isinstance(c, str) for c in frame.columns):
            self.feature_names_in_ = np.asarray([str(c) for c in frame.columns], dtype=object)
        return self

    def transform(self, X: Any) -> pd.DataFrame:
        check_is_fitted(self, attributes=["selected_indices_", "selected_features_"])
        frame = _as_frame(X)
        return pd.DataFrame(
            frame.iloc[:, self.selected_indices_].to_numpy(copy=True),
            columns=self.selected_features_,
            index=frame.index,
        )

    def get_feature_names_out(self, input_features: Any = None) -> np.ndarray:
        check_is_fitted(self, attributes=["selected_features_"])
        return np.asarray(self.selected_features_, dtype=object)
