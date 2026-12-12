# CleanIQ

**Smarter Data. Better Predictions.**

CleanIQ is a local Streamlit application for performance-driven automated data cleaning in machine learning. It profiles datasets, detects quality issues, generates compatible preprocessing candidates, evaluates them with cross-validation, and reserves a held-out test set for final model evaluation.

## Features

- CSV and Excel upload, synthetic sample dataset, and dataset configuration
- Transparent data-quality assessment and interactive visualisations
- Manual cleaning and adaptive pipeline optimisation
- Classification and regression support
- Leakage-aware train/CV/test workflow
- Pipeline and model ranking
- Rule-based explanations
- In-app pipeline, model and recommendation reporting

## Windows setup

```powershell
cd "C:\Users\laxmi\Desktop\KV\CleanIQ Data Cleaning"
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

Open the URL printed by Streamlit, typically `http://localhost:8501`.

## Generate the synthetic sample

```powershell
python scripts/generate_sample_data.py
```

The synthetic file is kept under `data/` and is clearly distinguished from real experimental datasets.

## Download a real-world dataset

```powershell
python scripts/download_dataset.py
```

This downloads the UCI Adult Census Income dataset directly from:
https://archive.ics.uci.edu/dataset/2/adult

Licence and terms are described on the UCI dataset page. Target: `income` (`<=50K` or `>50K`).

## Testing

```powershell
pytest -q
```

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

## Architecture

```mermaid
flowchart LR
  A[Upload / Sample] --> B[Profile & Assess]
  B --> C[Manual or Automated Cleaning]
  C --> D[Training/Testing Split]
  D --> E[Cross-Validated Pipeline Candidates]
  E --> F[Ranked Pipelines]
  F --> G[Held-Out Model Evaluation]
  G --> H[Recommendations]
```

## Adaptive pipeline selection

```mermaid
flowchart TD
  A[Analyse dataset characteristics] --> B[Remove incompatible candidates]
  B --> C[Include baseline and valid alternatives]
  C --> D[Cross-validation on training folds]
  D --> E[Rank mean and standard deviation]
  E --> F[Recommend best candidate]
  F --> G[User may override]
  G --> H[Evaluate final models on held-out test set]
```

## Repository placeholders

- GitHub repository: `[Add URL]`
- Video demonstration: `[Add URL]`

## Limitations and future work

The application cannot prove causality or guarantee generalisation. Future work may add time-series group-aware splits, larger distributed benchmarks, fairness analysis, richer feature selection and model calibration.
