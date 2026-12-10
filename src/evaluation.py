import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.base import clone

def get_folds(X, n_splits= 5, group_col="TS"):
    """ 
        Returns a list of (train_idx, val_idx) pairs, grouped by date.
        All rows of a given date are in the same fold, so validation always happens on unseen dates, as in the test set.
    
    """
    gkf = GroupKFold(n_splits=n_splits)
    return list(gkf.split(X, groups=X[group_col]))

def compute_metrics(r_true, proba, threshold=0.5):  
    """
        Computes a set of metrics for binary classification.
        r_true : true future returns (raw target, not the sign)
        proba : predicted probability that the return is positive 
    """
    r_true = np.asarray(r_true)
    proba = np.asarray(proba)
    
    y_true = (r_true > 0).astype(int)         # sign(r) (1 if r>0, 0 if r<=0)
    y_pred = (proba > threshold).astype(int)  # predicted sign
    
    correct = (y_true == y_pred)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, proba),
        "weighted_acc": np.sum(np.abs(r_true) * correct) / np.sum(np.abs(r_true))  
    }



def evaluate(model, X, r, folds, features, return_oof = False):
    """
    Cross-validates a classifier on the given folds.
    model    : sklearn-like classifier (fit / predict_proba), or a Pipeline
    X        : DataFrame with all columns
    r        : true future returns (raw target)
    folds    : list of (train_idx, val_idx) from get_folds
    features : list of columns to use
    return_oof : if True, also return out-of-fold probabilities
    """
    
    r = np.asarray(r) 
    y = (r > 0).astype(int)
    oof = np.full(len(X), np.nan)  # out-of-fold predictions
    results = []
    
    for k, (tr, va) in enumerate(folds):
        m = clone(model)                    # fresh, untrained copy
        m.fit(X[features].iloc[tr], y[tr])
        proba = m.predict_proba(X[features].iloc[va])[:, 1]

        oof[va] = proba
        metrics = compute_metrics(r[va], proba)
        metrics["fold"] = k
        results.append(metrics)

    res = pd.DataFrame(results).set_index("fold")
    res.loc["mean"] = res.mean()
    res.loc["std"] = res.iloc[:-1].std()   # std over the 5 folds only

    return (res, oof) if return_oof else res