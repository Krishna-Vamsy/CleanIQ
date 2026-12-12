# Scientific Methodology

CleanIQ evaluates preprocessing candidates without exposing held-out data to preprocessing fitting. Candidate pipelines are fitted and tested in cross-validation folds. The held-out split is made before optimisation and used only for the final model comparison.

Missing target values are removed. Repeated entity leakage is not automatically solved: users should exclude identifiers and supply domain-appropriate groups or splits. Time-series users should enable chronological splitting in future extensions.
