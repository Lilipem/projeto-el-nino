"""Download e parsing do ONI da NOAA, com fallback sintetico offline."""
from __future__ import annotations

import io
import urllib.request

import numpy as np
import pandas as pd

# mes central de cada trimestre movel (DJF -> jan, JFM -> fev, ...)
SEASON_TO_MONTH = {
    "DJF": 1, "JFM": 2, "FMA": 3, "MAM": 4, "AMJ": 5, "MJJ": 6,
    "JJA": 7, "JAS": 8, "ASO": 9, "SON": 10, "OND": 11, "NDJ": 12,
}


def download_oni(url: str, timeout: int = 20) -> pd.DataFrame:
    req = urllib.request.Request(url, headers={"User-Agent": "analisador-el-nino"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        text = resp.read().decode("utf-8", errors="replace")

    df = pd.read_csv(io.StringIO(text), sep=r"\s+", engine="python")
    df.columns = [c.strip().upper() for c in df.columns]
    df = df.rename(columns={"SEAS": "season", "YR": "year",
                            "TOTAL": "sst", "ANOM": "oni"})
    return _finalize(df)


def synthetic_oni(n_years: int = 74, seed: int = 42) -> pd.DataFrame:
    """Serie ONI artificial (soma de ciclos + ruido AR(1)) para rodar sem internet."""
    rng = np.random.default_rng(seed)
    n = n_years * 12
    t = np.arange(n)

    signal = np.zeros(n)
    for period_years, amp in [(3.5, 0.7), (5.0, 0.6), (2.4, 0.4), (7.0, 0.5)]:
        phase = rng.uniform(0, 2 * np.pi)
        signal += amp * np.sin(2 * np.pi * t / (period_years * 12) + phase)

    noise = np.zeros(n)
    for i in range(1, n):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.25)

    oni = np.round(signal + noise, 2)
    sst = np.round(27.0 + oni + rng.normal(0, 0.1, n), 2)

    start_year = 2026 - n_years
    seasons = list(SEASON_TO_MONTH)
    df = pd.DataFrame({
        "season": [seasons[i % 12] for i in range(n)],
        "year": [start_year + i // 12 for i in range(n)],
        "sst": sst,
        "oni": oni,
    })
    return _finalize(df)


def _finalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["oni"] = pd.to_numeric(df["oni"], errors="coerce")
    df["sst"] = pd.to_numeric(df["sst"], errors="coerce")
    df = df.dropna(subset=["oni"])
    df["month"] = df["season"].map(SEASON_TO_MONTH)
    df["date"] = pd.to_datetime(dict(year=df["year"], month=df["month"], day=1))
    df = df.sort_values("date").reset_index(drop=True)
    return df[["date", "season", "year", "sst", "oni"]]


def load_oni(url: str) -> tuple[pd.DataFrame, str]:
    """Baixa o ONI real; cai para o sintetico se o download falhar."""
    try:
        df = download_oni(url)
        if len(df) < 100:
            raise ValueError("poucos dados no download")
        return df, "noaa"
    except Exception as exc:
        print(f"download do ONI falhou ({exc}); usando serie sintetica")
        return synthetic_oni(), "sintetico"