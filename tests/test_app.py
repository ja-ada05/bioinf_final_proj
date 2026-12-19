from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from biomarker.custom_data import template_files


def test_streamlit_app_renders_offline_without_exceptions():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=120)
    app.run()
    assert not app.exception
    assert len(app.tabs) == 5
    tab_labels = [t.label for t in app.tabs]
    assert tab_labels == ["Data", "Model", "Explain", "Biomarker report", "Validation"]
    assert len(app.title) == 1 and "Biomarker Panel Finder" in app.title[0].value
    toggle = app.toggle[0]
    assert toggle.value is True  # offline is the safe default
    metric_values = {metric.label: metric.value for metric in app.metric}
    assert metric_values["Arrays"] == "120"
    assert metric_values["Patients"] == "60"
    assert metric_values["Pooled OOF AUC"] == "0.980"
    assert metric_values["Cross-cancer AUC"] == "0.916"
    assert metric_values["After replicate averaging"] == "72 rows"
    assert len(app.error) == 0


def test_streamlit_synthetic_workflow_generates_and_evaluates():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180)
    app.run()
    app.radio(key="dataset_source_label").set_value("Synthetic dataset (generated locally)").run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Samples"] == "120"
    assert metrics["Feature columns"] == "200"
    assert metrics["Pooled OOF AUC"] == "1.000"
    assert any("synthetic SYN_G" in info.value for info in app.info)
    assert any("You are analyzing a custom or synthetic dataset" in info.value for info in app.info)
    assert any(b.key == "reset_custom_default" for b in app.button)


def test_streamlit_uploaded_template_workflow_loads_and_evaluates():
    templates = template_files()
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180)
    app.run()
    app.radio(key="dataset_source_label").set_value("Upload custom expression + labels").run()
    uploaders = app.get("file_uploader")
    assert [u.key for u in uploaders] == ["upload_expression_file", "upload_metadata_file"]
    uploaders[0].set_value(
        ("expression_template.csv", templates["expression_template.csv"], "text/csv")
    ).run()
    app.get("file_uploader")[1].set_value(
        ("metadata_template.csv", templates["metadata_template.csv"], "text/csv")
    ).run()
    app.button(key="load_uploaded").click().run()
    assert not app.exception
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Samples"] == "24"
    assert metrics["Patients"] == "12"
    assert metrics["Feature columns"] == "40"
    assert metrics["Pooled OOF AUC"] == "1.000"
    assert any("Loaded 24 samples" in s.value for s in app.success)
    assert any("Uploaded dataset — exploratory only" in sub.value for sub in app.subheader)
