import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class OutlierCapper(BaseEstimator, TransformerMixin):
    def __init__(self, factor: float = 1.5):
        self.factor = factor
        self.bounds_: dict = {}

    def fit(self, X, y=None):
        X = pd.DataFrame(X).copy()
        self.bounds_ = {}
        for col in X.columns:
            if pd.api.types.is_numeric_dtype(X[col]):
                q1, q3 = X[col].quantile([.25, .75])
                iqr = q3 - q1
                self.bounds_[col] = (q1 - self.factor * iqr, q3 + self.factor * iqr)
        return self

    def transform(self, X):
        X = pd.DataFrame(X).copy()
        for col, (low, high) in self.bounds_.items():
            X[col] = X[col].clip(lower=low, upper=high)
        return X


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Encode training-fold category frequencies for high-cardinality features."""

    def fit(self, X, y=None):
        frame = pd.DataFrame(X).copy()
        self.feature_names_ = list(frame.columns)
        self.missing_token_ = object()
        self.mappings_ = {}
        for col in self.feature_names_:
            values = frame[col].astype(object).where(frame[col].notna(), self.missing_token_)
            self.mappings_[col] = values.value_counts(normalize=True).to_dict()
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        output = np.zeros((len(frame), len(self.feature_names_)), dtype=float)
        for index, col in enumerate(self.feature_names_):
            values = frame[col].astype(object).where(frame[col].notna(), self.missing_token_)
            output[:, index] = values.map(self.mappings_[col]).fillna(0.0).to_numpy(dtype=float)
        return output
