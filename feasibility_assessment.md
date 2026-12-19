# Gene-expression biomarker classifier — feasibility assessment

**Assessed:** 18 December 2026  
**Scope:** review of the plan and live checks of its data, APIs, and software assumptions. No application code was implemented and the original plan was not changed. Temporary downloads and test packages were removed afterwards; the project workspace was empty before and contains only this report at hand-off.

## Bottom line

The project is **technically feasible and the primary data are available**, but the plan should not be implemented verbatim. The main scientific idea (a small, interpretable gene panel evaluated on patient-grouped folds) is sound. The required changes are mostly about validation design, dependency versions, and how the external dataset and LLM report are represented.

The most important findings are:

1. **GEO data are real and usable.** GSE19804 has 120 samples: 60 tumor and 60 adjacent-normal samples from **60 matched patients**, all on GPL570. The values are already RMA-normalized log2 expression.
2. **GSE15471 is not a same-task external validation set.** It is pancreatic cancer, not lung cancer, and contains 78 arrays from 36 patients, including six technical-replicate arrays. It can support an exploratory *cross-cancer* transfer test, not a claim that a lung biomarker generalizes to another lung cohort.
3. **The plan's validation code leaks patient identity.** Replace `StratifiedKFold` with patient-grouped CV. The patient IDs are recoverable for all 60 primary patients, so the plan's "if we can parse them" condition is resolved: we can, so we should.
4. **The unpinned install is currently broken in a clean environment.** `GEOparse` 2.0.4 imports an undeclared `six` dependency. Also, scikit-learn 1.10 removed the `penalty` argument used in the plan's skeleton; the newest install fails on that code, while the already-installed scikit-learn 1.9.1 gives a deprecation warning.
5. **The LLM report path uses the selected DeepSeek provider.** The original plan assumed Anthropic. The chosen provider is **DeepSeek**, which offers an OpenAI-compatible API. At assessment time no key was configured; during implementation the user added a key to a gitignored local `.env`, and one live `deepseek-flash` report generation subsequently succeeded and was cached. MyGene.info and Enrichr work without keys, and the rest of the app does not need an LLM. See “LLM provider decision” below.
6. **The zero-download breast-cancer dataset is not an expression fallback.** It is a small set of nuclear-image measurements. It can smoke-test widgets, but it cannot exercise probe mapping, gene panels, gene SHAP explanations, or the biological report.

## What was actually checked

| Item | Result | Status |
|---|---|---|
| Primary accession | GSE19804 is public on GEO: “Genome-wide screening of transcriptional modulation in non-smoking female lung cancer in Taiwan” | Verified |
| Primary design | 120 samples = 60 tumor + 60 adjacent normal; 60/60 patients have both tissues; platform GPL570 | Verified |
| Primary labels | `phenotype_data` tissue field: `lung cancer` ×60, `paired normal adjacent` ×60 | Verified |
| Primary values | 54,675 probes × 120 samples; no missing values; range 3.0427–14.8903; RMA steps described in metadata | Verified |
| Backup accession | GSE15471 is public: “Whole-Tissue Gene Expression Study of Pancreatic Ductal Adenocarcinoma”; GPL570 | Verified |
| Backup design | 78 arrays, 36 patients, 39 tumor + 39 normal arrays. 33 patients have one of each; three patients have technical replicates of both tissues | Verified |
| External values | 54,675 probes × 78 samples; no missing values; range 2.1358–14.7935; RMA described in metadata | Verified |
| Probe annotation | GPL570 annotation is present in the GEOparse family download; `gpl.table` has 54,675 rows | Verified |
| GEOparse loader | `get_GEO('GSE19804', destdir=...)` downloaded a 50.6 MB family-SOFT record in about 42 s; `pivot_samples('VALUE')` returned 54,675 × 120; cached load was about 10 s | Works after adding `six` |
| MyGene.info | Live queries for SFTPC, AGER, SPP1, NAPSA, FOLR1, CEACAM6, NKX2-1, TOP2A returned one human hit each with a non-empty summary | Works, no key |
| Enrichr | Live upload and enrichment requests returned results for KEGG and GO Biological Process libraries | Works, with throttling/format caveats |
| Anthropic | Endpoint reachable; HTTP 401 without an API key. SDK installed in the isolated test; no key present in the session environment | Blocked for live use |
| DeepSeek (selected) | Official docs list `https://api.deepseek.com` as the OpenAI-compatible base URL and `DEEPSEEK_API_KEY` as the credential variable. After the user configured `.env`, one live `deepseek-flash` request succeeded (5.8 s; 5,733 total tokens) and its grounded report was cached locally | Verified live |
| Machine resources | 12 logical CPUs, 17.1 GB RAM (roughly 7.1 GB free when checked), about 354 GB free disk | More than sufficient |
| Workspace | Empty project directory; no existing code or repository to conflict with | Clean start |

### Sources

- GSE19804: <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE19804>
- GSE15471: <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE15471>
- MyGene.info: <https://mygene.info/>
- Enrichr: <https://maayanlab.cloud/Enrichr/>

## Environment findings

The machine has two relevant Python installations:

- Default `python` on `PATH`: **Python 3.15.0**, with numpy 2.5.4, pandas 3.0.6, scikit-learn 1.9.1, xgboost, matplotlib, seaborn, scipy, requests, but **no GEOparse, shap, streamlit, or anthropic**.
- Anaconda at `C:\Users\adaad\anaconda3\python.exe`: **Python 3.12.4**, with older project-relevant packages such as scikit-learn 1.4.2 and streamlit 1.32.0, but not the full planned stack.

I tested a clean, isolated Python 3.12 install rather than modifying either existing environment. The relevant results were:

| Package in the isolated test | Version | Finding |
|---|---|---|
| GEOparse | 2.0.4 | Imports only after manually installing `six`; the package metadata lists numpy, pandas, requests, tqdm but not six. Its module imports `six`. |
| scikit-learn | 1.10.0 | The plan's `LogisticRegression(penalty="l1", solver="liblinear", C=0.1)` raises `TypeError: unexpected keyword argument 'penalty'`. The API has changed (new signatures include `alpha`, `l1_ratio`, `alphas`, `l1_ratios`). |
| shap | 0.54.1 | Imports successfully. End-to-end explanation on the project pipeline was not tested. |
| streamlit | 1.68.0 | Imports successfully. No app existed to launch. |
| anthropic | 2.22.0 | Imports successfully. The SDK requires credentials only when called. |
| pandas / numpy / scipy | 3.1.2 / 2.5.5 / 1.18.1 | Installed and imported alongside the above in the isolated test. |

The existing Python 3.15 environment's scikit-learn 1.9.1 accepts the plan's old logistic-regression call, but emits a `FutureWarning` saying `penalty` was deprecated in 1.8 and will be removed in 1.10. The clean install resolves the newest versions and breaks the skeleton.

**Recommendation:** use a dedicated Python 3.12 environment, pin the complete dependency set, add `six` explicitly, and choose one scikit-learn API generation deliberately. Pinning scikit-learn `<1.10` (for example 1.9.x) matches the plan's code with deprecation warnings; using the latest 1.10 requires rewriting the model calls to its new parameter names. Do not rely on the unpinned install command as written.

## Part-by-part assessment

### 1. Data loading and label parsing — feasible

`GEOparse.get_GEO("GSE19804", destdir="./cache")` works once `six` is installed. It returns 120 samples, the GPL570 platform, `phenotype_data`, and an expression table after `pivot_samples("VALUE")` with shape 54,675 probes × 120 samples. For an offline demo, the family-SOFT file is the local cache to retain; the loader should be given that file from `cache/` rather than trying the network first.

Labels should come from metadata, not from array order. For the primary dataset, parse both the tissue characteristic and the numeric patient identifier from sample titles (`...2T` / `...2N`). For GSE15471 the label is in a different characteristic field (`sample: tumor` / `sample: normal`), and the patient ID is in another field. The plan's generic "label parsing" therefore needs a small per-dataset adapter plus assertions on expected counts and class balance. Do not hard-code one `characteristics_ch1` layout: GEOparse expands those columns into numbered, named fields.

### 2. Probe-to-gene mapping — feasible, with details the plan omits

In the actual GEOparse `gpl.table`:

- The symbol column is **`Gene Symbol`** (capital S), not `Gene symbol` as in the standalone GPL570 annotation download. Using the wrong spelling fails.
- Of 54,675 probes, 8,893 have a blank symbol and 2,796 contain `///` multiple symbols. The remaining single-symbol rows represent 21,655 unique symbols. Counts differ slightly if another annotation snapshot is used, so compute them at runtime and report them.
- Many genes have multiple probes. The plan's "highest mean expression" collapse is workable, but it leaves two decisions unspecified: how to handle blank and multi-symbol probes (recommended: exclude them, or document an explicit rule) and when to choose the winning probe.

If the probe with the highest mean is chosen using all samples, including held-out test samples, the preprocessing has seen the test data. The effect is usually small because it is unsupervised, but for a strict evaluation do the expression-dependent probe choice inside each training fold. The final mapping must be frozen from the training data and then reused unchanged on external data. The same concern applies to the planned "top ~5,000 by variance" filter: it belongs inside the CV pipeline, not before splitting.

### 3. Modeling and panel extraction — feasible, but the panel-size control is not what the plan implies

The three model families are viable:

- **L1 logistic regression:** sparse linear coefficients, fast, directly interpretable on standardized features. It does not guarantee a chosen number of genes; the number of non-zero coefficients depends on `C`, solver, scaling, and the training fold. A `panel size` slider cannot both mean "force k genes" and merely tune an L1 model. Either tune `C` inside training and report whatever sparsity results, or use a selector that genuinely forces exactly k features.
- **Univariate selection + logistic regression:** naturally supports an exact k, but the univariate ranking must be learned inside each training fold. Ranking the full dataset first is supervised leakage.
- **Random forest:** viable for comparison, but impurity importance is dense, biased toward high-cardinality/correlated features, and unstable on 120 samples with thousands of probes. Extracting "top 10–20 genes" would require an explicit top-k step after fitting inside each fold. I would treat it as a comparison model, not the primary interpretable panel unless it is clearly justified.

For honest selection, do not choose the method, panel size, `C`, or preprocessing by looking at the same CV score that is then reported as the final performance. Either nest the selection (outer patient-grouped evaluation, inner tuning) or hold out a patient-disjoint final test set before looking at it. A high-profile final panel refit on all primary patients is fine as the final model, but it must not be presented as having an independent score from those same patients.

**Quick smoke check (not a result to quote):** I fitted a simple StandardScaler + L1 logistic pipeline on top-variance genes using GSE19804 and patient-grouped 5-fold CV. Mean AUC was about 0.98, and the full fit produced 11 non-zero coefficients at one setting. Applying that fitted model to deduplicated GSE15471 gave AUC around 0.92. This confirms the data contain a learnable signal and that the stack can run on this machine. It is deliberately a rough check: the variance filter and probe collapse were not fully nested per fold, and the external mapping was computed from external values. Those numbers should not appear in a final report.

Other evaluation points:

- The effective primary sample size is **60 patients**, not 120 independent samples. Confidence intervals should reflect patient-level resampling; fold-to-fold AUC differences of a few thousandths are noise.
- The plan's example `StratifiedKFold(5, ...)` is not acceptable for the paired primary data. Use `StratifiedGroupKFold` with patient groups (shuffled, fixed seed) or an equivalent patient-grouped scheme. All 60 patients have both classes, so grouping is directly possible.
- Report threshold-free measures (AUC, ideally patient-clustered confidence intervals) and, if a confusion matrix is shown, state and justify the threshold. Do not tune the threshold on the test folds.

### 4. External validation — data available, but the planned interpretation is invalid

GSE15471 confirms the platform is the same GPL570, but not the clinical question. Its tumors and adjacent normal pancreas are a different tissue and disease with different cellular composition (including a prominent stromal component). A high cross-cancer AUC would show some shared tumor-versus-normal expression axis; it would not validate a lung-cancer biomarker.

Specific issues:

- There are **78 arrays, not 72**: patients 30162, 40728, and 41027 each have a normal, a normal `_rep`, a tumor, and a tumor `_rep`. Treat the replicates as repeated technical measurements of the same patient/tissue, not independent samples. Averaging log2 replicates by patient and tissue gives 36 pairs (72 rows), or use a pre-specified single array per patient/tissue with a sensitivity analysis. Any resampling must be clustered by patient.
- The GSE15471 description also says one patient pair was excluded from further analysis because a sample failed quality control, yet the deposited series matrix still contains all 36 patients and there is no ready QC-failure flag in the series matrix fields I inspected. This needs checking against the associated publication before making strong claims using all 36.
- Sample-level expression distributions differ: GSE19804 sample medians were essentially identical at ~6.028, while GSE15471 sample medians ranged ~5.293–5.546, with a different overall range. A model and scaler fitted only on GSE19804 therefore faces a cohort shift. AUC may survive a shift while a probability threshold does not; accuracy or a confusion matrix transferred to GSE15471 would be misleading without calibration analysis.
- The model, gene-collapse rule, scaler, selected panel, hyperparameters, and threshold must all be frozen from the primary cohort and applied once to the external cohort. Do not re-select genes, probes, or hyperparameters using GSE15471 labels.

**Recommendation:** keep GSE19804 as the sole primary development dataset. If external validation is included, either (a) treat GSE15471 explicitly as an exploratory cross-cancer transfer test, or preferably (b) find and verify a separate lung cancer cohort with tumor and normal tissue on a compatible platform; that requires a new data-availability check before it is promised. A 36-pair pancreatic set can be a valuable stress test, but it is not a substitute for an independent lung cohort.

### 5. SHAP explanations — feasible

Shap is installed in the tested stack and fits the intended local GUI. For the L1/univariate logistic models, `shap.LinearExplainer` gives additive contributions in log-odds from the transformed features; for random forest, `shap.TreeExplainer` is the relevant route. SHAP is a property of the fitted model, not biological proof: correlated genes share credit unstably, and coefficients/importances from 60 patients can change between folds. Present SHAP as model explanation on held-out or out-of-fold predictions, keep gene names mapped back from selected features, and avoid causal language. The package import was verified; pipeline-specific plotting remains an implementation task.

### 6. Biological annotation and pathway enrichment — APIs work, report must stay grounded

- **MyGene.info:** no key. Live symbol queries returned a single human hit with a summary for all eight genes I tried. Other panel genes may lack a useful summary; handle missing text rather than letting an LLM invent it.
- **Enrichr:** no key, and current libraries include `KEGG_2026`, `KEGG_2021_Human`, `GO_Biological_Process_2026`, and older versions. Two practical details: `addList` needs multipart/form data (a URL-encoded request returned HTTP 400), and it returned `Content-Type: text/html` even though the body was JSON. A second rapid upload triggered HTTP 429. Throttle requests, retry 429s with backoff, parse the body explicitly, and pin the library name in the saved response.
- Enrichr on a 10–20 gene *predictive panel* is an over-representation screen, not evidence that a pathway drives disease. Terms can be driven by one or two genes; in my test the top results included generic terms such as ECM–receptor interaction, AGE–RAGE signaling, and diabetic cardiomyopathy. Report the overlapped input genes and adjusted p-values and describe results as exploratory. Use a larger, properly designed differential-expression list if pathway mechanism is the actual question.
- **LLM report:** the plan originally assumed Anthropic and did not name a model. DeepSeek is now the chosen provider; its API is OpenAI-compatible and also offers an Anthropic-format endpoint. Use the OpenAI SDK with the DeepSeek base URL, or direct HTTPS, rather than the Anthropic SDK pointed at Anthropic's own service. Ground the prompt only in the retrieved MyGene summaries and the computed enrichment table; mark the report as generated/interpretive, not clinical advice or established fact. Keep the LLM optional: deterministic per-gene retrieval plus a template gives most of the value and works offline.

### 7. Streamlit app and offline operation — feasible, with cache design requirements

Streamlit installed and imported in the test environment; the proposed local architecture is appropriate and the machine is more than capable of running a 120-sample model. I did not build or launch a GUI because no application exists yet.

For a genuinely offline demo:

- Pre-download and commit/cache the primary family-SOFT and platform annotation; load only from cache in demo mode.
- Cache MyGene/Enrichr JSON and any generated report on disk. Cache-first behavior should not wait on network timeouts.
- An arbitrary newly selected model/panel size cannot have an LLM report offline unless that exact configuration was pre-generated. Lock the demo configuration or show a clear fallback rather than promising every interactive choice works disconnected.
- `@st.cache_data` / `@st.cache_resource` are reasonable, but cache keys must include dataset, preprocessing version, method, hyperparameters, and panel size. Avoid caching stale pickled models silently after code or data changes.
- `sklearn.datasets.load_breast_cancer` is bundled and zero-download, but its 30 features are cell-nucleus measurements, not gene expression. Use it only in a clearly labelled UI/pipeline smoke-test mode; it cannot stand in for any biological output of the real project.

## Recommended decisions before implementation

1. **Scope the claim to the primary lung cohort** and use patient-grouped, nested validation. Treat GSE15471 as optional exploratory cross-cancer transfer; only add an external lung dataset after verifying ancestry, sample counts, labels, and pairing.
2. **Adopt a reproducible Python 3.12 environment with pinned dependencies.** Add `six`, decide whether to pin scikit-learn 1.9.x or rewrite for 1.10, and record versions in a lockfile. This was not persisted during the assessment.
3. **Rewrite the model design as a selection procedure, not a single pipeline.** Define how k, C, method, and panel are chosen without looking at the reported evaluation scores; force k explicitly if a k slider is required.
4. **Make the LLM an optional report layer.** DeepSeek has been selected as the provider. Configure `DEEPSEEK_API_KEY` in the running environment and use its OpenAI-compatible endpoint, or proceed with the fully functional deterministic annotation report; precompute only the demo's selected panel for offline use.
5. **Keep the offline/demo path honest.** Separate the real expression workflow from any breast-cancer widget smoke test.

With those changes, I would rate the project as **green to proceed**: the data are available, the signal is strong enough to study, the hardware is adequate, and the external APIs work apart from the missing LLM credential. None of the issues found is a fundamental technical blocker; the main risk is presenting an overly optimistic or biologically overclaimed result if the original validation and panel-selection wording is kept unchanged.

## LLM provider decision

The user selected a **DeepSeek API key** after the assessment. DeepSeek's official documentation states that its API is available in OpenAI- and Anthropic-compatible formats:

- OpenAI-compatible base URL: `https://api.deepseek.com`
- Environment variable: `DEEPSEEK_API_KEY`
- Documented model names at the time checked: `deepseek-flash` and `deepseek-v4-pro`
- Example SDK dependency: `openai` (not installed in the default environment when checked)

The implementation therefore uses `DEEPSEEK_API_KEY` rather than `ANTHROPIC_API_KEY`, with a configurable model name defaulting to `deepseek-flash`. DeepSeek's Anthropic-compatible endpoint also exists, but using the documented OpenAI SDK path is clearer and avoids carrying an unnecessary Anthropic-specific dependency. The user supplied the key locally in a gitignored `.env`; it is never printed, committed, or written into report caches. Keep configuring it in the shell/environment that launches the app. The LLM call remains optional and its output is cached; all non-LLM project components can be built and tested without it.

Sources: [DeepSeek — Your First API Call](https://api-docs.deepseek.com/quick_start/your_first_api_call) and [DeepSeek — Models & Pricing](https://api-docs.deepseek.com/quick_start/pricing).
