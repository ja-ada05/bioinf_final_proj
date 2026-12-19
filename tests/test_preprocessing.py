from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from biomarker.preprocessing import (
    GeneCollapseTransformer,
    TopVarianceSelector,
    TreeImportanceSelector,
)


def test_gene_collapse_uses_training_means_and_freezes_probe_choice():
    X_train = pd.DataFrame(
        {"p_low": [1.0, 2.0], "p_high": [5.0, 6.0], "other": [0.0, 0.0]},
        index=["train_a", "train_b"],
    )
    # On unseen/test values, p_low is artificially made much larger. A frozen
    # transform must still use the training-chosen p_high.
    X_test = pd.DataFrame(
        {"p_low": [100.0, 200.0], "p_high": [1.0, 2.0], "other": [9.0, 8.0]},
        index=["test_a", "test_b"],
    )
    collapse = GeneCollapseTransformer({"p_low": "GENE_A", "p_high": "GENE_A", "other": "GENE_B"})
    collapse.fit(X_train)
    assert collapse.selected_probes_ == ["p_high", "other"]
    assert collapse.genes_ == ["GENE_A", "GENE_B"]
    out = collapse.transform(X_test)
    assert list(out.columns) == ["GENE_A", "GENE_B"]
    assert out["GENE_A"].tolist() == [1.0, 2.0]
    assert not any("p_low" in p for p in collapse.selected_probes_)


def test_top_variance_selector_fits_only_on_training_values():
    rng = np.random.default_rng(0)
    train = pd.DataFrame(rng.normal(size=(20, 5)), columns=list("abcde"))
    train["d"] *= 10.0
    train["e"] *= 5.0
    test = pd.DataFrame(rng.normal(size=(2, 5)), columns=list("abcde"))
    test["a"] *= 1000.0  # would dominate if test values were used to choose genes
    selector = TopVarianceSelector(k=2)
    selector.fit(train)
    assert selector.selected_features_ == ["d", "e"]
    out = selector.transform(test)
    assert list(out.columns) == selector.selected_features_
    assert len(out.columns) == 2


def test_tree_importance_selector_returns_exactly_k_genes(synthetic_dataset):
    collapse = GeneCollapseTransformer(synthetic_dataset.gene_map).fit(synthetic_dataset.expression)
    genes = collapse.transform(synthetic_dataset.expression)
    selector = TreeImportanceSelector(k=5, n_estimators=8, random_state=1)
    selector.fit(genes, synthetic_dataset.samples["label"].to_numpy())
    out = selector.transform(genes)
    assert out.shape == (len(genes), 5)
    assert len(set(out.columns)) == 5
    assert list(out.columns) == selector.selected_features_
    assert np.isfinite(selector.ranked_importances_).all()
