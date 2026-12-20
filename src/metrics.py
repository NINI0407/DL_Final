"""Scoring shared by every model, so the comparison table is apples to apples."""
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr


def score(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred = np.asarray(y_pred, dtype=np.float64).ravel()
    err = y_pred - y_true

    ss_res = float((err ** 2).sum())
    ss_tot = float(((y_true - y_true.mean()) ** 2).sum())

    # A constant prediction has zero variance, so correlation is undefined there.
    constant = np.allclose(y_pred, y_pred[0])

    return {
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "MAE": float(np.abs(err).mean()),
        "R2": 1.0 - ss_res / ss_tot,
        "Pearson": np.nan if constant else float(pearsonr(y_true, y_pred)[0]),
        "Spearman": np.nan if constant else float(spearmanr(y_true, y_pred)[0]),
    }


def table(results: dict[str, dict]) -> pd.DataFrame:
    """results: model name -> score() dict. Sorted best RMSE first."""
    return (pd.DataFrame(results).T
            .sort_values("RMSE")
            .round({"RMSE": 4, "MAE": 4, "R2": 4, "Pearson": 4, "Spearman": 4}))
