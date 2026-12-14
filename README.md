# CleanIQ

**Smarter Data. Better Predictions.**

CleanIQ is a Streamlit application for performance-driven automated data cleaning. It assesses dataset quality, compares preprocessing pipelines through cross-validation, evaluates machine-learning models, and provides evidence-based recommendations.

## Features

- CSV and Excel dataset upload
- Synthetic demonstration dataset
- Data-quality assessment and visualisation
- Manual and automated cleaning
- Classification and regression optimisation
- Cross-validated pipeline ranking
- Held-out test-set model comparison
- PDF analysis report generation
- High-cardinality frequency encoding
- Leakage-aware 80:20 train/test workflow
- Automated preprocessing candidate generation

## Methodology

- Target and excluded identifiers are separated from input features.
- The original uploaded dataset remains available unchanged.
- Exact duplicate rows are removed from the cleaned copy before the model split; the original export remains available.
- A reproducible 80:20 held-out split is made before fitting preprocessing.
- Stratified classification splits are used when feasible.
- Cross-validation occurs only on training data.
- The test set is used once for final model evaluation.
- Missing targets are excluded and documented.
- Preprocessing, scaling, encoding and optional IQR capping are fitted inside the scikit-learn pipeline.

## Basic workflow

1. Upload a CSV or Excel file.
2. Explicitly select the target variable and confirm the suggested problem type.
3. Review the data-quality assessment.
4. Run adaptive pipeline optimisation.
5. Compare machine-learning models on the held-out test set.
6. Review recommendations, then generate the PDF report and download experiment outputs from **Export and Reports**.

Use the **Next page** control at the bottom of each page to move through the app; the final page returns to Home.

## Memory-constrained deployments

The app defaults to sequential cross-validation/model fits, one Random Forest worker and a 32 MB scikit-learn pairwise working-memory limit for KNN imputation. This reduces overlapping working memory without reducing dataset rows, model candidates or evaluation accuracy. Set `CLEANIQ_LIGHTWEIGHT_MODE=0` to allow up to two CV workers and estimator threads when the host has sufficient memory. Set `CLEANIQ_MEMORY_LIMIT_MB` when the container limit is not exposed through cgroups; memory checks use this value to show pre-operation warnings. Estimates are approximate and do not guarantee that a 512 MB instance can run every dataset/model combination. Large KNN-imputation candidates are explicitly marked skipped by the existing resource guard; the ranking explains why and retains all rows.

## Scientific methodology

- Target values are separated from input features.
- Missing target values are excluded.
- Training and held-out test data are split before model evaluation.
- Preprocessing is fitted only on training or cross-validation data.
- Classification splits use stratification when feasible.
- Random seed: `42`.
- Pipeline ranking uses training-set cross-validation.
- The held-out test set is used only for final model comparison.
- Baseline and selected preprocessing are compared on the same held-out split and model set.
- Results do not establish causality or universal cleaning effectiveness.

Direct target copies are flagged for review, but indirect leakage cannot be ruled out automatically; review features and exclude identifiers or post-outcome data. Fully identical repeated observations are indistinguishable from accidental duplicate records, so confirm that removing them is appropriate for the dataset.

Manual cleaning is for exports and does not feed model evaluation. Evaluation starts from the original dataset, with preprocessing fitted inside each training fold.

## Data quality score

`100 - missing% - duplicate row% penalty - outlier row% penalty - constant-column% penalty - infinite-value% penalty`

Duplicate, outlier, constant and infinite penalties are capped to avoid negative or overly extreme scores. This score is descriptive, not a universal measure of predictive quality. Before/after scores are directly comparable only when the source column schema is unchanged.

## Architecture

```mermaid
flowchart LR
  A[Upload Dataset] --> B[Quality Assessment]
  B --> C[Cleaning and Preprocessing]
  C --> D[Training/CV/Test Split]
  D --> E[Pipeline Optimisation]
  E --> F[Model Comparison]
  F --> G[Recommendations and PDF Report]
```
