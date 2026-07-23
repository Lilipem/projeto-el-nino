from __future__ import annotations

import numpy as np

from src.data.features import classify_enso


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = y_pred - y_true
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {"rmse": rmse, "mae": mae, "r2": r2}


def classification_accuracy(y_true: np.ndarray, y_pred: np.ndarray,
                            el_nino: float = 0.5, la_nina: float = -0.5) -> float:
    tc = [classify_enso(v, el_nino, la_nina) for v in y_true]
    pc = [classify_enso(v, el_nino, la_nina) for v in y_pred]
    if not tc:
        return 0.0
    return sum(a == b for a, b in zip(tc, pc)) / len(tc)