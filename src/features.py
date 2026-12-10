import numpy as np
import pandas as pd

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
