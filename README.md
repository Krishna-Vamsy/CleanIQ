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

<<<<<<< HEAD
## Methodology

- Target and excluded identifiers are separated from input features.
- Original data is kept unchanged.
- A reproducible 80:20 held-out split is used before preprocessing fit operations.
- Stratified classification splits are used when feasible.
- Cross-validation occurs only on training data.
- The test set is used once for final model evaluation.
- Missing targets are excluded and documented.
- Preprocessing, scaling and encoding are fitted inside the scikit-learn pipeline.

## Data quality formula

`100 - missing% - duplicate row% penalty - outlier row% penalty - constant-column% penalty - infinite-value% penalty`

Duplicate, outlier, constant and infinite penalties are capped to avoid negative or overly extreme scores. This score is descriptive, not a universal measure of predictive quality.
=======
## Basic workflow

1. Upload a CSV or Excel file.
2. Select the target variable and problem type.
3. Review the data-quality assessment.
4. Run adaptive pipeline optimisation.
5. Compare machine-learning models on the held-out test set.
6. Review recommendations and generate a PDF report.

## Scientific methodology

- Target values are separated from input features.
- Missing target values are excluded.
- Training and held-out test data are split before model evaluation.
- Preprocessing is fitted only on training or cross-validation data.
- Classification splits use stratification when feasible.
- Random seed: `42`.
- Pipeline ranking uses training-set cross-validation.
- The held-out test set is used only for final model comparison.
- Results do not establish causality or universal cleaning effectiveness.
>>>>>>> cfff029 (Update project README)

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
