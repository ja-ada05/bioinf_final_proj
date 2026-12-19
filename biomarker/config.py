"""Project-wide constants and the locked reference configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_DIR = ROOT_DIR / "cache"

PRIMARY_ACCESSION = "GSE19804"
EXTERNAL_ACCESSION = "GSE15471"

PRIMARY_TITLE = (
    "Genome-wide screening of transcriptional modulation in non-smoking "
    "female lung cancer in Taiwan"
)
EXTERNAL_TITLE = "Whole-Tissue Gene Expression Study of Pancreatic Ductal Adenocarcinoma"

METHOD_LABELS = {
    "l1_logistic": "L1 logistic (tuned sparsity)",
    "univariate_logistic": "Univariate F-test + logistic",
    "random_forest": "Random forest (top-k panel)",
}

# Fixed in advance because it is simple to explain: the top k genes by an
# in-training-fold F-test feed a regularized linear classifier on exactly k genes.
# The full set of methods is still available for exploratory comparison in the GUI.
REFERENCE_METHOD = "univariate_logistic"
REFERENCE_PANEL_SIZE = 15

# Candidate regularization strengths for L1. In scikit-learn >=1.10, alpha = 1 / C.
L1_ALPHAS = (1.0, 3.0, 10.0, 30.0)
DEFAULT_L1_ALPHA = 10.0
UNIVARIATE_LOGISTIC_ALPHA = 1.0
RF_RANK_N_ESTIMATORS = 200
RF_FINAL_N_ESTIMATORS = 300

# Enrichr libraries are pinned to explicit API library names. These two are the
# offline-cached reference libraries; the app also offers older names if online.
DEFAULT_ENRICHR_LIBRARIES = (
    "KEGG_2026",
    "GO_Biological_Process_2026",
)
ENRICHR_LIBRARY_CHOICES = (
    "KEGG_2026",
    "GO_Biological_Process_2026",
    "KEGG_2021_Human",
    "GO_Biological_Process_2025",
    "GO_Biological_Process_2023",
    "KEGG_2019_Human",
)

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-flash"


@dataclass(frozen=True)
class ExperimentConfig:
    """Settings that define a complete, reproducible model-selection experiment."""

    method: str = REFERENCE_METHOD
    panel_size: int = REFERENCE_PANEL_SIZE
    n_splits: int = 5
    inner_splits: int = 4
    random_state: int = 42
    top_variance: int = 5000
    n_estimators: int = RF_FINAL_N_ESTIMATORS
    rank_n_estimators: int = RF_RANK_N_ESTIMATORS
    n_jobs: int = -1
    n_bootstrap: int = 2000

    def __post_init__(self) -> None:
        if self.method not in METHOD_LABELS:
            raise ValueError(f"Unknown method: {self.method!r}")
        if not 2 <= self.panel_size <= 100:
            raise ValueError("panel_size must be between 2 and 100")
        if self.n_splits < 2 or self.inner_splits < 2:
            raise ValueError("n_splits and inner_splits must be at least 2")
        if self.top_variance < 2:
            raise ValueError("top_variance must be at least 2")
        if self.top_variance < self.panel_size:
            raise ValueError("top_variance must be at least panel_size")

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "panel_size": self.panel_size,
            "n_splits": self.n_splits,
            "inner_splits": self.inner_splits,
            "random_state": self.random_state,
            "top_variance": self.top_variance,
            "n_estimators": self.n_estimators,
            "rank_n_estimators": self.rank_n_estimators,
            "n_jobs": self.n_jobs,
            "n_bootstrap": self.n_bootstrap,
        }


REFERENCE_CONFIG = ExperimentConfig()
