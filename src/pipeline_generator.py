import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder
from .transformers import FrequencyEncoder


def build_preprocessor(num_cols, cat_cols, imputer="median", scaler="standard", encoding="onehot", frequency_cols=None):
    if imputer == "mean":
        num_imp = SimpleImputer(strategy="mean")
    elif imputer == "mode":
        num_imp = SimpleImputer(strategy="most_frequent")
    elif imputer == "knn":
        num_imp = KNNImputer(n_neighbors=5)
    else:
        num_imp = SimpleImputer(strategy="median")

    cat_imp = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    if scaler == "standard":
        scaler_obj = StandardScaler(with_mean=False)
    else:
        scaler_obj = {"minmax": MinMaxScaler(), "robust": RobustScaler(), "none": "passthrough"}[scaler]

    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=True)

    transformers = []
    if num_cols:
        transformers.append(("numeric", Pipeline([
            ("imputer", num_imp), ("scaler", scaler_obj)
        ]), num_cols))
    if cat_cols:
        transformers.append(("categorical", Pipeline([
            ("imputer", cat_imp), ("encoder", encoder)
        ]), cat_cols))
    if frequency_cols:
        transformers.append(("frequency", FrequencyEncoder(), frequency_cols))
    if not transformers:
        transformers.append(("identity", "passthrough", []))
    return ColumnTransformer(transformers, remainder="drop")
