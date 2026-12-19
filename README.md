# Biomarker Panel Finder

A local, reproducible research demo that finds a small gene panel separating lung tumor from adjacent normal tissue, validates it without patient leakage, explains the fitted model with SHAP, and produces a grounded biological summary.

> **Research and educational use only.** This is not a diagnostic device, clinical advice, or a validated biomarker product. The primary cohort is a narrow, paired, public microarray dataset, and the optional pancreatic dataset is only a cross-cancer stress test.

## What is implemented

- **Verified GEO data:** GSE19804 (lung; 120 arrays from 60 patients) and GSE15471 (pancreas; 78 arrays from 36 patients), downloaded as GEO family-SOFT files and cached locally.
- **Dataset-specific validation:** labels come from parsed metadata; all 60 primary patients have one tumor and one adjacent-normal array. Probe collapse keeps only unambiguous single-symbol probes.
- **Leakage-safe preprocessing:** probe choice, top-variance filtering, univariate selection, forest importance ranking, scaling, and L1 tuning all happen inside training folds. Outer evaluation uses `StratifiedGroupKFold` grouped by patient.
- **Three model options for exploratory comparison:**
  1. **Univariate F-test + logistic regression** — exactly `k` genes; this is the pre-specified locked reference (`k=15`).
  2. **L1 logistic** — sparsity is selected by inner-CV regularization; no forced `k`.
  3. **Random forest top-k panel** — a training-fold forest ranks genes, keeps exactly `k`, and a second forest is fitted on only those `k`.
- **Interpretable results:** pooled out-of-fold ROC AUC, accuracy/sensitivity/specificity at a display threshold of 0.5, patient-cluster bootstrap 95% intervals, fold table, confusion matrix, and ROC curve.
- **SHAP:** summary plot, single-sample waterfall, and mean absolute SHAP ranking for the active model. Linear contributions are log-odds additive values; tree contributions are on the probability scale.
- **Biological evidence:** live/cached MyGene.info gene summaries and Enrichr over-representation for explicitly named libraries, with overlap genes and adjusted p-values. No key is needed for these APIs.
- **DeepSeek narrative:** optional, grounded, cached Markdown generation through the OpenAI-compatible DeepSeek endpoint. A fully deterministic evidence summary works with no key and no network.
- **Offline-first Streamlit GUI:** five tabs (Data, Model, Explain, Biomarker report, Validation); cache-only mode is ON by default.
- **Custom data input:** generate a paired synthetic expression dataset locally, or upload a normalized expression matrix plus sample metadata. Custom/synthetic datasets get their own patient-grouped evaluation, SHAP explanations, and exploratory report handling; they never overwrite the locked reference caches. See “Add new data to the demo” below.
- **Tests:** 35 offline tests covering data, preprocessing, nested evaluation, SHAP, annotations, reports (including the real OpenAI SDK transport against a local mock DeepSeek-compatible endpoint), the reference artifact, custom/synthetic ingestion, and headless app renders of the built-in, synthetic, and upload workflows.

## Locked reference result

The reference configuration was fixed in advance for interpretability rather than chosen because it had the highest observed score:

```text
method=univariate_logistic, panel_size=15, top_variance=5000,
outer StratifiedGroupKFold=5, random_state=42
```

Dataset: GSE19804, GPL570, RMA-normalized log2 expression, 120 arrays from 60 patients.

| Metric (pooled out-of-fold predictions) | Value | Patient-cluster bootstrap 95% CI |
|---|---:|---:|
| ROC AUC | **0.9797** | 0.9453–0.9997 |
| Accuracy at threshold 0.5 | **0.9667** | 0.9333–0.9917 |
| Sensitivity | 0.9667 | — |
| Specificity | 0.9667 | — |
| Brier score | 0.0327 | — |

Confusion matrix at 0.5: TN 58, FP 2, FN 2, TP 58. The threshold was not tuned on held-out folds. The fold AUCs were 0.944, 1.000, 0.979, 1.000, 1.000; with only 12 held-out patients per fold, small fold-to-fold differences are not meaningful.

### Final reference panel

All 15 genes are selected inside the training folds during validation. The table is the final refit on all 120 primary samples; `signed_weight` is its standardized logistic log-odds coefficient (positive = higher expression pushes toward tumor).

| Rank | Gene | Direction in tumor | Signed weight |
|---:|---|---|---:|
| 1 | COL10A1 | higher | +1.4233 |
| 2 | GOLM1 | higher | +1.2740 |
| 3 | SPOCK2 | lower | −1.1080 |
| 4 | RTKN2 | lower | −0.4495 |
| 5 | KANK3 | lower | −0.3523 |
| 6 | GPM6A | higher | +0.2910 |
| 7 | NCKAP5 | lower | −0.2281 |
| 8 | SH3GL3 | lower | −0.2260 |
| 9 | PCAT19 | higher | +0.1797 |
| 10 | GRK5 | lower | −0.1599 |
| 11 | CCM2L | lower | −0.1376 |
| 12 | CA4 | lower | −0.1099 |
| 13 | AGER | lower | −0.0783 |
| 14 | SGCG | lower | −0.0463 |
| 15 | CCBE1 | lower | −0.0269 |

AGER is a known lung differentiation marker that is lower in tumor, so its presence with a negative weight is biologically plausible. That agreement is a sanity check, not proof that the whole panel is mechanistically specific.

### Exploratory cross-cancer transfer

The frozen primary model (same probe choice, panel, scaler, and classifier) was applied **once** to GSE15471, a pancreatic ductal adenocarcinoma cohort on the same GPL570 platform:

- 78 deposited arrays from 36 patients, 39 tumor and 39 normal. Three patients (30162, 40728, 41027) have technical replicates of both tissues.
- Averaging technical replicates within patient/tissue gives **72 rows = 36 matched pairs**; six replicate arrays are removed.
- Cross-cancer AUC after replicate averaging: **0.9159**. All-array AUC as a sensitivity check: 0.9250.
- No external accuracy or confusion matrix is reported: calibration, prevalence, and tissue/cellular composition differ. This is not validation of a lung biomarker in an independent lung cohort.
- GSE15471's series description notes that one patient pair was excluded for quality control, yet the deposited matrix still contains all 36 patients without a clear QC-failure flag. Treat the transfer as hypothesis-generating.

### Annotation findings for this panel

- All 15 final-panel genes have MyGene.info human records. PCAT19 has no summary text in the record, and the deterministic report says so explicitly instead of inventing one.
- Enrichr returned terms for `KEGG_2026` and `GO_Biological_Process_2026`; **no term passed adjusted p < 0.05**. The GUI and report show the top-ranked terms for transparency, labelled as not statistically significant. Many overlaps are only one or two genes. This is an honest negative enrichment result, not evidence of a pathway mechanism.

## Run the demo

The project workspace already has a tested `.venv` and complete offline cache. From the project directory, the simplest launcher is the `.cmd` file, which is not subject to PowerShell script-execution policy:

```powershell
.\run_demo.cmd
```

This launches Streamlit locally at <http://localhost:8501> with cache-only mode on. You can also bypass PowerShell policy for just this process:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\run_demo.ps1
```

Or skip the launcher scripts entirely and call Python directly:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

The app reads only local cache in its default mode; it does not contact GEO, MyGene.info, Enrichr, or DeepSeek. Uncheck **Cache-only mode** only when you want live annotation calls for an uncached exploratory panel or want to generate a new DeepSeek report.

### Tabs

1. **Data** — counts, sample balance, feature-annotation accounting, and label-blind PCA for whichever dataset is active (built-in, synthetic, or uploaded). There is deliberately no `load_breast_cancer` expression fallback: those features are cell-nucleus measurements, not gene expression.
2. **Model** — active result, out-of-fold metrics/plots, and an exploratory configuration form. L1's actual sparsity depends on its tuned penalty; univariate and forest methods use exactly `k` genes. Changing settings after seeing scores makes a result exploratory, and the GUI labels it as such.
3. **Explain** — SHAP summary, single-sample waterfall picker, and ranked panel with mean absolute SHAP. SHAP explains the final fitted model; it is not a causal/biological proof or an extra validation score.
4. **Biomarker report** — cached/live MyGene summaries, selected Enrichr library, deterministic Markdown download, and the optional DeepSeek narrative.
5. **Validation** — frozen reference-model transfer to GSE15471 with replicate handling and explicit warnings about its exploratory, cross-cancer nature. Exploratory configurations in the GUI are not tuned against this external dataset.

## Add new data to the demo

The **Dataset for analysis** control in the sidebar switches the active data source. This is session-only and never modifies `cache/raw`, `cache/processed`, or the locked GSE19804 artifact. The Validation tab always continues to show the untouched GSE19804→GSE15471 reference transfer; it does not claim to validate a custom model.

### Synthetic dataset

Choose **Synthetic dataset (generated locally)**. Defaults create 60 paired patients, 200 features, and a planted signal in 20 features with alternating up/down tumor effects. Controls adjust number of patients, features, planted signal count, effect strength, and random seed. Press **Generate / refresh synthetic dataset** to apply changed settings.

The generated `SYN_G####` identifiers are deliberately not real gene symbols. A synthetic run is only a code-path sanity check: it should recover the planted rule, not be interpreted biologically. MyGene.info, Enrichr, and DeepSeek are disabled for synthetic panels; the report tab instead shows the simulation design and planted feature names. The synthetic dataset still goes through the same in-fold probe/gene collapse, top-variance filter, selection, scaling, grouped CV, SHAP, and model comparison code.

### Upload expression + metadata

Choose **Upload custom expression + labels**. The sidebar provides valid downloadable templates:

- **Expression matrix:** a CSV or TSV (optionally gzip-compressed), default orientation **samples in rows**. The first column is the sample identifier and every other column is a numeric feature. For a transposed matrix choose **samples in columns**; then the first column is the feature identifier and remaining columns are samples.
- **Metadata:** one row per sample. Required columns are `sample_id` and `label` (aliases such as `Sample ID`, `Diagnosis`, `condition`, `class` are recognized). Labels are case-insensitive: `tumor`/`tumour`/`cancer`/`malignant`/`1` vs `normal`/`healthy`/`control`/`benign`/`0`. Optional `patient_id` identifies paired or repeated samples. If omitted, every sample is its own group and the validation is unpaired. Optional `title` is used for display.
- **Feature identifiers:** **gene symbols** are the direct one-to-one case (recommended for an external gene-level matrix). **GPL570 probe IDs** reuse the cached unambiguous single-symbol annotation; unknown probe columns are excluded from modeling. Auto-detect chooses GPL570 mode when at least half of columns match cached GPL570 probe IDs. Gene-symbol mode is case-insensitively checked for duplicate symbols and excludes blank/`///` ambiguous labels.
- **Scale:** values are expected to be pre-normalized log2-like expression. Leave the transform unchecked for RMA/log2 matrices. For raw nonnegative intensities, tick `log2(x + 1)`; negative values are rejected if that transform is selected.

Uploads are parsed from the bytes in this session; they are not written to disk. Files up to 50 MB each are accepted. Validation requires at least 20 usable genes, at least 4 samples per class, and at least 5 distinct `patient_id` groups per class so patient-grouped 5-fold CV is meaningful. Errors are shown in the sidebar (for example missing samples, duplicate headers, non-numeric cells, or too few groups). The default after loading is univariate F-test + logistic regression with `k=15`, 5-fold `StratifiedGroupKFold`, and 1,000 patient-cluster bootstrap resamples. Changing method/k in the Model tab re-runs the same leakage-safe procedure on the custom dataset. 

For uploaded **real gene symbols**, the deterministic biological summary works offline for whatever annotation cache already exists; uncached MyGene/Enrichr records require turning cache-only mode off. The optional DeepSeek report is available only from cached evidence for that exact uploaded panel/evidence, or live after unchecking cache-only mode. Uploaded values must be normalized appropriately for the question; the demo does not replace a GEO/Bioconductor preprocessing pipeline. Do not upload patient-identifiable data to a public demo or send it to third-party APIs without the appropriate permission.

## Reproduce the environment and caches

Tested stack: **Windows, Python 3.15.0 (64-bit), pip 26.2.1**. The pinned versions also publish Python 3.12–3.15 wheels; Python 3.12+ is recommended. The `.venv` folder is local and should not be committed.

```powershell
# Run from the project root. Adjust `python` if another 3.12+ interpreter is preferred.
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt

# Download/verify the two GEO cohorts and write processed caches (~100 MB raw + ~37 MB processed).
.\.venv\Scripts\python.exe scripts\prepare_cache.py

# Rebuild the locked reference model, SHAP-capable pipeline, external check, and annotation caches.
.\.venv\Scripts\python.exe scripts\build_demo.py
```

`requirements.txt` lists the direct pinned packages. `requirements-lock.txt` freezes the complete transitive environment tested here. Two dependency gotchas found during assessment are handled: `six` is pinned explicitly because GEOparse 2.0.4 imports it without declaring it, and the code uses scikit-learn 1.10's new `alpha`/`l1_ratio`/`alphas` API rather than the removed `penalty` argument or the soon-to-be-removed `liblinear` solver (`newton-cd` is used for L1).

`cache/` contains:

- `raw/` — original GEO family-SOFT downloads (about 101 MB).
- `processed/` — validated `Dataset` objects with expression, labels, patient IDs, and annotations (about 37 MB).
- `results/reference_artifact.joblib` — fitted reference pipeline, out-of-fold predictions, metrics, external predictions, and annotation bundle.
- `results/reference_summary.json` — human-readable audit summary.
- `annotations/` — per-gene MyGene JSON and per-panel/per-library Enrichr JSON.
- `reports/reference_deterministic.md` — offline evidence summary.
- `reports/reference_deepseek.md` and its matching cached JSON — the one live `deepseek-flash` narrative generated from the retrieved evidence; optional, and loaded from cache in offline mode.

All cache files were produced from this workspace and are local to the project; no API keys are stored in them.

## DeepSeek configuration

DeepSeek is the selected LLM provider. The app uses the official OpenAI-compatible endpoint:

```text
base_url = https://api.deepseek.com   (DEEPSEEK_BASE_URL can override)
model    = deepseek-flash              (DEEPSEEK_MODEL can override; deepseek-v4-pro also documented)
key      = DEEPSEEK_API_KEY
```

The `openai` Python SDK is installed. Configure the key in either way:

1. Set `DEEPSEEK_API_KEY` in the shell/environment that launches Streamlit.
2. Copy `.env.example` to `.env`, fill in the key locally, and leave `.env` uncommitted (it is in `.gitignore`).

Do not paste a real key into source code, reports, or chat. The app never writes the key to the report cache and error messages are sanitized. It does not send requests merely because a key exists: in cache-only mode it never contacts DeepSeek; with cache-only off, the user must click **Generate DeepSeek report**.

The prompt supplies only the retrieved MyGene summaries and Enrichr terms for the active panel. It instructs the model to avoid unsupported biological claims, label the text generated/research-only/not clinical advice, treat adjusted p ≥ 0.05 as not significant, and note missing data. Thinking mode is disabled for this short grounding task so latency/cost are predictable and the configured temperature applies. The narrative is cached by panel and evidence digest for offline reuse. Without a key, the deterministic evidence summary and all other app features remain fully usable.

**Live verification completed:** after the user configured `.env`, one real request to the OpenAI-compatible DeepSeek endpoint succeeded with `deepseek-flash` on 2026-12-18 (5.8 s; provider-reported usage: 4,361 prompt + 1,372 completion = 5,733 tokens). The generated report is cached at `cache/reports/deepseek_9d6d214094b5dc89_0165cf490896.json` and copied for convenient reading to `cache/reports/reference_deepseek.md`. A subsequent run loads that cache without a key or network request. The cached output correctly states that no pathway passed adjusted p < 0.05, notes that PCAT19 has no MyGene summary, labels uncertain annotations as predicted, and includes a research-only/not-clinical-advice disclaimer. The actual `.env` key is not written to any cache artifact.

## Validation design details

- **Unit of independence:** 60 patients, not 120 arrays. Each outer fold holds out whole patients; a patient's tumor and normal always appear in the same fold.
- **Probe collapse:** only unambiguous single-symbol GPL570 probes are used (42,986 of 54,675 rows; 21,655 symbols). The probe with highest mean is chosen using training-fold samples only. Blank and `///` multi-symbol probes are excluded.
- **Top variance:** top 5,000 genes by training-fold variance. It is not computed once on all samples before CV.
- **Univariate logistic:** `SelectKBest(f_classif, k=15)` + `StandardScaler` + L2 logistic (`alpha=1.0`) inside each training fold. No held-out patient affects selection or scaling.
- **L1 logistic:** candidate `alpha` values `1, 3, 10, 30` (`alpha=1/C`) tuned by an inner patient-grouped CV on training data only; final refit tunes again on all primary data. Its reported panel is the set of non-zero coefficients, not a forced `k`.
- **Random forest:** training-fold 200-tree forest ranks candidate genes, exactly `k` are retained, then a 300-tree forest is fitted on only those `k`.
- **Reference uncertainty:** percentile patient-cluster bootstrap (2,000 resamples) on pooled out-of-fold AUC and accuracy. This reflects paired within-patient correlation; fold variation is also shown.
- **No test-fold decision tuning:** displayed accuracy uses a fixed 0.5 threshold; AUC is the main threshold-free metric. Reported metrics are pooled out-of-fold predictions.

The original plan's detailed checks and sources are retained in `feasibility_assessment.md`, including a later update recording the DeepSeek provider choice.

## Project layout

```text
app.py                         Streamlit GUI entry point
biomarker/
  config.py                    constants, methods, locked ExperimentConfig
  data_loader.py               GEO download, caches, label parsing, replicate dedup
  preprocessing.py             fold-fitted collapse/top-variance/tree-ranking transformers
  modeling.py                  pipelines, nested grouped evaluation, metrics, external transfer
  explain.py                   LinearExplainer/TreeExplainer computation and figures
  annotations.py               MyGene.info + multipart Enrichr clients and JSON cache
  report.py                    deterministic report, DeepSeek client, prompt grounding, cache
  custom_data.py               synthetic generator, upload parser/validation, CSV templates
  artifacts.py                 reference artifact save/load
scripts/
  prepare_cache.py             raw download -> processed cache
  build_demo.py                locked reference evaluation + external + annotations
tests/                         35 pytest tests (offline)
cache/                         local data, annotations, reports, fitted reference artifact
requirements.txt               direct pinned dependencies
requirements-dev.txt           runtime + pytest
requirements-lock.txt          full tested transitive lock
.env.example                   placeholder configuration; no real secret
run_demo.ps1                   one-command offline launch
run_demo.cmd                   Command Prompt/double-click launcher (no PowerShell policy involved)
feasibility_assessment.md      original assessment + provider update
```

## Tests

```powershell
.\.venv\Scripts\python.exe -m pytest
```

The suite uses tiny synthetic paired datasets for transformer/leakage/SHAP/report behavior, exercises upload parsing/orientation/gzip/validation/template round trips and the synthetic generator, checks the actual cached reference artifact and external summary, exercises the real OpenAI SDK against a temporary localhost mock server, and renders the Streamlit app headlessly with `streamlit.testing.v1.AppTest` including both new-data workflows. It makes no external network calls and needs no API key. Latest run: **35 passed**.

## Known limitations

- This is tumor-versus-adjacent-normal classification in 60 mostly late-stage, non-smoking female lung cancer patients from Taiwan; it is not a screening or all-lung-cancer claim.
- Strong differential expression makes the task relatively easy. The contribution is an interpretable workflow with honest uncertainty, not a claim of superiority over existing signatures.
- A single 5-fold grouped split was used for the locked reference; 60 patients give wide uncertainty and modest reproducibility by design.
- The 0.5 threshold is not clinically calibrated. External accuracy is intentionally omitted.
- Enrichr uses library-gene over-representation, not a matched differential-expression background; no pathway term is significant here. MyGene summaries are database annotations and may be generic, outdated, or absent for some genes (e.g., PCAT19).
- Phenotype/QC caveats in GSE15471 remain unresolved; GSE15471 is exploratory cross-cancer evidence only. An independent same-indication lung cohort would be needed for true external validation.
- Custom uploads and synthetic datasets are exploratory session-only analyses. Model scores from uploaded data depend entirely on that dataset's normalization, label quality, patient grouping, and sampling; they are not added to the locked reference result and should not be presented as clinically validated.
