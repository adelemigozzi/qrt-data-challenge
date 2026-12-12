import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

RET_COLS = [f"RET_{k}" for k in range(1, 21)]
SV_COLS = [f"SIGNED_VOLUME_{k}" for k in range(1, 21)]

def build_features(X):
    """
    Adds engineered features to X (returns a copy).
    """
    
    X = X.copy()

    # --- Missing-value flags
    X["SV1_missing"] = X["SIGNED_VOLUME_1"].isna().astype(int)
    X["TURNOVER_missing"] = X["MEDIAN_DAILY_TURNOVER"].isna().astype(int)
    

    # --- Return aggregates
    for h in [5, 10, 20]:
        X[f"RET_MEAN_{h}"] = X[[f"RET_{k}" for k in range(1, h + 1)]].mean(axis=1)
    X["RET_VOL_20"] = X[RET_COLS].std(axis=1)
    X["RET_SHARPE_20"] = X["RET_MEAN_20"] / (X["RET_VOL_20"] + 1e-8)
    
        # --- Volume aggregates
    for h in [5, 20]:
        X[f"SV_MEAN_{h}"] = X[[f"SIGNED_VOLUME_{k}" for k in range(1, h + 1)]].mean(axis=1)
        
        # --- Turnover (log, very skewed)
    X["LOG_TURNOVER"] = np.log(X["MEDIAN_DAILY_TURNOVER"] + 1e-4)
    
    # --- Per-date features: compare each allocation to the others that day
    g = X.groupby("TS")
    X["RET_MEAN_5_DEMEANED"] = X["RET_MEAN_5"] - g["RET_MEAN_5"].transform("mean")
    X["RET_MEAN_5_RANK"] = g["RET_MEAN_5"].rank(pct=True)
    X["N_ALLOC_DATE"] = g["ALLOCATION"].transform("size")
    
    return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips each column at quantiles learned on the training data."""

    def __init__(self, lower=0.005, upper=0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.lower, axis=0)
        self.hi_ = np.nanquantile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return np.clip(X, self.lo_, self.hi_)
    
    
    
def make_preprocessor(ret_cols, other_num_cols, flag_cols, cat_cols=("GROUP",)):
    """Preprocessing for linear models and the MLP (fitted on train only)."""
    ret_pipe = Pipeline([
        ("winsor", Winsorizer()),
        ("impute", SimpleImputer(strategy="constant", fill_value=0)),
        ("scale", StandardScaler()),
    ])
    num_pipe = Pipeline([
        ("winsor", Winsorizer()),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("ret", ret_pipe, list(ret_cols)),
        ("num", num_pipe, list(other_num_cols)),
        ("flags", "passthrough", list(flag_cols)),
        ("cat", OneHotEncoder(handle_unknown="ignore"), list(cat_cols)),
    ])
    
    
def get_feature_lists():
    ret = RET_COLS + ["RET_MEAN_5", "RET_MEAN_10", "RET_MEAN_20",
                      "RET_MEAN_5_DEMEANED"]
    other_num = SV_COLS + ["SV_MEAN_5", "SV_MEAN_20", "RET_VOL_20",
                           "RET_SHARPE_20", "LOG_TURNOVER",
                           "RET_MEAN_5_RANK", "N_ALLOC_DATE"]
    flags = ["SV1_missing", "TURNOVER_missing"]
    cat = ["GROUP"]
    return ret, other_num, flags, cat