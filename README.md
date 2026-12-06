# CENG 463 Machine Learning – Take-Home Midterm (Fall 2026-27)

Code, notebooks and (locally) results for the take-home midterm.
Questions 1, 2, 4 and 5 use the **Adult Income** dataset (OpenML). Question 3 (regression) uses the **California Housing** dataset (scikit-learn).

## Status

| Part | Topic | Notebook(s) | Status |
|------|-------|-------------|--------|
| Q1 | Data audit, leakage-safe preprocessing, leakage demos | `00`–`04` | Done |
| Q2 | Classifiers (LogReg, Naive Bayes, kNN), metrics, error analysis | `05` | Done |
| Q3 | Regression and regularization (California Housing) | `08` | Done |
| Q4 | Decision trees and ensembles | `06` | Done |
| Q5 | Robustness, bootstrap, model selection, final test | `07` | Done, final test run once |

## Repository layout

```
common.py            shared constants, data loading, split, preprocessors, model pipelines
data/                adult_8000.csv (notebook 00), california_housing.csv (notebook 08, downloaded on first run)
notebooks/           numbered notebooks, run in order
results/             tables (csv) and figures (png) written by the notebooks
report/              LaTeX source of the report (kept locally, not in git)
requirements.txt     pinned package versions
```

`results/` and `report/` are listed in `.gitignore` (only `results/.gitkeep` is tracked), so they are produced locally and included in the submission ZIP.

## Environment

- Python 3.13 with the packages in `requirements.txt`
- Install: `pip install -r requirements.txt`
- Notebook 00 downloads Adult from OpenML and notebook 08 downloads California Housing through scikit-learn (first run only, then cached in `data/`), so these two need an internet connection. All other notebooks read the saved CSV.
- Global random seed: `SEED = 42` (in `common.py`). Q5 cross-validation uses `SEED + 1` so its folds differ from the ones used for tuning.

## How to reproduce

Run the notebooks in this order, each with "Restart kernel and Run All". Every notebook starts with `sys.path.append("..")` and imports `common.py`, so start Jupyter/VS Code from the project root or open the notebooks from `notebooks/`.

1. `00_prepare_data.ipynb` – downloads Adult (OpenML v2, 48,842 rows) and writes a stratified 8,000-row subsample (`data/adult_8000.csv`, seed 42).
2. `01_audit.ipynb` – data audit (types, missing values, anomalies, class balance).
3. `02_split_and_preprocessing.ipynb` – stratified 60/20/20 train/validation/test split and the preprocessing pipeline.
4. `03_leakage_demo.ipynb` – leakage demonstrations (feature selection outside CV, scaler outside CV, target-derived feature).
5. `04_near_duplicates.ipynb` – near-duplicate check; also exports the audit table for the report.
6. `05_q2_classifiers.ipynb` – tunes and evaluates the Q2 models, writes `results/q2_best_params.json`.
7. `06_q4_trees_ensembles.ipynb` – tunes and evaluates the Q4 models, writes `results/q4_best_params.json`.
8. `07_q5_selection.ipynb` – repeated CV, robustness, paired bootstrap, multi-criteria selection, frozen config, single final test evaluation.
9. `08_q3_regression.ipynb` – Question 3 on California Housing: audit, Dummy/OLS/Ridge/Lasso/tree/forest, complexity curves, coefficient paths, correlated-predictor stability, residual analysis. It is independent of the notebooks above (it only imports `SEED` from `common.py`).

Notebook 07 rebuilds the candidate models from `q2_best_params.json` and `q4_best_params.json`, so notebooks 05 and 06 must be run first. Notebook 08 can be run at any time.

## Evaluation protocol

- The data is split **before** any fitting: 4,800 train / 1,600 validation / 1,600 test (stratified).
- All preprocessing (imputation, scaling, encoding, binning) lives inside scikit-learn pipelines and is fitted on training data only.
- Hyperparameters are tuned with 5-fold stratified cross-validation on the training set. The selection metric is Macro-F1.
- The validation set is used for model comparison, robustness and bootstrap analysis.
- **The test set is used exactly once**, in the last cell of notebook 07. That cell is guarded:
  - `RUN_FINAL_TEST` must be `True` to evaluate.
  - After the evaluation it writes `results/q5_test_done.txt`. If this file exists, the cell only displays the saved results (`results/q5_test_results.csv`) and does not evaluate again.
  - A fresh checkout has no `results/q5_test_done.txt`, so running notebook 07 there with `RUN_FINAL_TEST = True` performs the single test evaluation again. Do not delete the marker file in the working copy that produced the reported numbers.
- The selected model and all decisions are saved in `results/q5_frozen_config.json` before the test evaluation.
- Note on the re-run of notebook 07: the test was evaluated on 2026-12-05 at 15:51. After that, the test cell was changed so that it shows the saved results instead of raising an error, and notebook 07 was re-run once (16:01) to check that it runs cleanly. The test was not evaluated again. This re-run overwrote `q5_frozen_config.json`, and the copy `q5_frozen_config_original.json` was also made after the re-run, so both files show a time after the test. The re-run also changed the timing-based cost scores slightly. The candidates, hyperparameters, weights, selection rule and selected model are the same in both runs. Details are in the reproducibility appendix of the report.
- Question 3 uses its own 60/20/20 split (seed 42) of California Housing. Only train and validation are used there; its test part is never touched.

## Main design choices

- Dropped columns: `fnlwgt` (sampling weight, not a person attribute) and `education` (duplicates `education-num`).
- Missing values: median imputation for numeric features, a constant `"Missing"` category for categorical features.
- Naive Bayes is evaluated in two forms: Bernoulli NB on quantile-binned and one-hot features, and Gaussian NB on scaled numeric plus one-hot features.
- Q5 candidates (best of each family by CV Macro-F1): LogReg, Gaussian NB, DecisionTree, RandomForest, GradientBoosting.
- Q5 robustness scenario: Gaussian noise added to the numeric validation features, with severity 0.25, 0.5 and 1.0 times each feature's training standard deviation (5 noise draws per severity, same corrupted copies for all models).
- Q5 bootstrap: 2,000 resamples, sampling unit is one validation row, percentile 95% intervals.
- Q3: scaling lives inside pipelines (not for trees); Ridge and Lasso strengths and the tree/forest settings are tuned by 5-fold CV with RMSE; errors are reported in US dollars (the target is in units of $100,000). Outliers are counted but not removed. The target is capped at about $500,000 in the data, which matters for the residual analysis.
- Q5 selection: weighted multi-criteria score (performance, robustness, interpretability, cost, simplicity). The interpretability and simplicity scores and the weights are the author's judgement and are justified in the report.

## Outputs

Each notebook saves its tables and figures to `results/` with the question prefix (`q1_`, `q2_`, `q3_`, `q4_`, `q5_`). The report refers to these files.

## Report

The LaTeX source is in `report/` (`main.tex` plus one file per question: `q1.tex`, `q2.tex`, `q3.tex`, `q4.tex`, `q5.tex`, `q5e.tex`, `q1_protocol_figure.tex`) and is compiled to PDF. The submitted ZIP contains the report source, the PDF, the tables and figures, and this code.

## LLM usage

LLMs were used for coding help and for explaining topics, drafting and checking the report text. Details are in the LLM Usage Disclosure section of the report.