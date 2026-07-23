from __future__ import annotations

import numpy as np
import pandas as pd


def classify_enso(oni: float, el_nino: float = 0.5, la_nina: float = -0.5) -> str:
    if oni >= el_nino:
        return "El Nino"
    if oni <= la_nina:
        return "La Nina"
    return "Neutro"


def intensity(oni: float) -> str:
    a = abs(oni)
    if a < 0.5:
        return "-"
    if a < 1.0:
        return "Fraco"
    if a < 1.5:
        return "Moderado"
    if a < 2.0:
        return "Forte"
    return "Muito forte"


def build_features(df: pd.DataFrame, window: int, horizon: int,
                   el_nino: float = 0.5, la_nina: float = -0.5) -> pd.DataFrame:
    """Monta lags, medias moveis e sazonalidade. O alvo e o ONI em +horizon meses."""
    df = df.copy()

    for lag in range(1, window + 1):
        df[f"oni_lag_{lag}"] = df["oni"].shift(lag)

    df["oni_roll_mean_3"] = df["oni"].rolling(3).mean()
    df["oni_roll_mean_6"] = df["oni"].rolling(6).mean()
    df["oni_roll_std_6"] = df["oni"].rolling(6).std()
    df["oni_trend_3"] = df["oni"] - df["oni"].shift(3)

    month = df["date"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month / 12)
    df["month_cos"] = np.cos(2 * np.pi * month / 12)

    df["target"] = df["oni"].shift(-horizon)
    df["target_class"] = df["target"].apply(
        lambda v: classify_enso(v, el_nino, la_nina) if pd.notna(v) else np.nan)

    return df.dropna().reset_index(drop=True)


def feature_columns(window: int) -> list[str]:
    lags = [f"oni_lag_{lag}" for lag in range(1, window + 1)]
    extras = ["oni", "oni_roll_mean_3", "oni_roll_mean_6", "oni_roll_std_6",
              "oni_trend_3", "month_sin", "month_cos"]
    return extras + lags