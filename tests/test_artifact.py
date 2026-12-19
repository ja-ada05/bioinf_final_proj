from __future__ import annotations

from biomarker.artifacts import load_reference_artifact
from biomarker.config import (
    DEFAULT_CACHE_DIR,
    REFERENCE_METHOD,
    REFERENCE_PANEL_SIZE,
)


def test_locked_reference_artifact_meets_reported_protocol():
    payload = load_reference_artifact(DEFAULT_CACHE_DIR)
    assert payload["schema_version"] == 1
    assert payload["is_reference_configuration"] is True
    ev = payload["evaluation"]
    assert ev.config["method"] == REFERENCE_METHOD
    assert ev.config["panel_size"] == REFERENCE_PANEL_SIZE
    assert ev.config["n_splits"] == 5
    assert ev.config["random_state"] == 42
    assert len(ev.panel) == REFERENCE_PANEL_SIZE
    assert ev.panel["gene"].is_unique
    assert len(ev.oof) == 120
    assert ev.fold_metrics["fold"].tolist() == [1, 2, 3, 4, 5]
    assert ev.fold_metrics["n_test"].sum() == 120
    assert (ev.oof.groupby("patient_id")["fold"].nunique() == 1).all()
    fold_patient_sets = [set(part["patient_id"]) for _, part in ev.oof.groupby("fold")]
    for i in range(len(fold_patient_sets)):
        for j in range(i + 1, len(fold_patient_sets)):
            assert fold_patient_sets[i].isdisjoint(fold_patient_sets[j])
    assert ev.pooled_metrics["auc"] > 0.9
    lo, hi = ev.ci["auc_95ci"]
    assert lo <= ev.pooled_metrics["auc"] <= hi
    assert lo < hi
    # This well-known lung differentiation marker should be down in tumor in
    # the locked, pre-specified panel.
    ager = ev.panel.loc[ev.panel["gene"] == "AGER"].iloc[0]
    assert ager["direction"] == "lower in tumor"
    assert ager["signed_weight"] < 0


def test_locked_external_transfer_is_exploratory_and_replicate_aware():
    payload = load_reference_artifact(DEFAULT_CACHE_DIR)
    ext = payload["external"]
    assert "exploratory cross-cancer transfer" in ext["scope"]
    assert ext["n_arrays_raw"] == 78
    assert ext["n_patients"] == 36
    assert ext["n_arrays_after_deduplication"] == 72
    assert ext["technical_replicates_removed"] == 6
    assert ext["replicate_patients"] == ["30162", "40728", "41027"]
    assert ext["n_dedup_per_class"] == {"normal": 36, "tumor": 36}
    assert ext["auc_deduplicated"] > 0.8
    predictions = ext["predictions"]
    assert len(predictions) == 72
    assert predictions["sample_id"].is_unique
    assert predictions["patient_id"].nunique() == 36
    assert predictions["y_prob"].between(0, 1).all()
    # Deliberately no threshold-based external performance is emitted.
    assert "accuracy" not in ext
    assert "confusion" not in ext
    assert 0.5 < ext["auc_all_arrays_sensitivity"] < 1.0


def test_reference_annotations_and_report_cache_are_present():
    payload = load_reference_artifact(DEFAULT_CACHE_DIR)
    bundle = payload["annotation_bundle"]
    genes = payload["evaluation"].panel["gene"].tolist()
    assert bundle["genes"] == genes
    assert len(bundle["mygene"]) == len(genes)
    assert all(entry["status"] == "ok" for entry in bundle["mygene"])
    assert set(bundle["enrichr"]) == {"KEGG_2026", "GO_Biological_Process_2026"}
    all_terms = []
    for library, result in bundle["enrichr"].items():
        assert result["status"] == "ok"
        assert len(result["terms"]) > 0
        all_terms.extend(result["terms"])
    # At the cached snapshot no term passes BH-FDR 0.05; this is an honest
    # negative enrichment result and must not be described as significant.
    assert not any(
        isinstance(t.get("adjusted_p_value"), (int, float)) and t["adjusted_p_value"] < 0.05
        for t in all_terms
    )
    report = payload["deterministic_report"]
    assert "No language model was used" in report
    assert "No term passed adjusted p < 0.05" in report
    assert "not clinical advice" in report
