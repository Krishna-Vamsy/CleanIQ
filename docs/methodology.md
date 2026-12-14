# Scientific Methodology

CleanIQ evaluates preprocessing candidates without exposing held-out data to preprocessing fitting. Exact full-row duplicates are removed from the cleaned modeling copy; a reproducible 80:20 held-out split is then made before optimisation. Candidate pipelines are fitted and tested in training-only cross-validation folds. Imputation, scaling, encoding and optional IQR capping are fitted inside each fold. Baseline and selected preprocessing are evaluated with the same models, primary metric and held-out split.

Missing target values are excluded. Manual cleaning is only used for cleaned-data exports; it is not used to fit or evaluate models. Evaluation starts from the original dataset, with preprocessing fitted inside the training pipeline.

Direct copies of the target are flagged for review, but indirect or domain-specific leakage is not automatically detected. Users should exclude identifiers and post-outcome features; repeated entities may require group-aware splits. The current application uses a random split and does not provide group- or time-aware validation.

Exact full-row duplicates are indistinguishable from valid repeated measurements that match in every field. The original dataset remains available for export; confirm that removing exact repeated rows is appropriate for the dataset.

Data-quality scores are descriptive. Compare before and after scores only when the source column schema is unchanged; encoded ML-ready data is reported separately because its dimensions and representation differ.
