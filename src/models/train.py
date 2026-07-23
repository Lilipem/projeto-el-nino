"""Treina LSTM e XGBoost em varios horizontes e compara com um baseline de
persistencia. Salva metricas, previsoes e a projecao a partir do fim da serie.

Uso: python -m src.models.train
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from src.config import CONFIG, resolve
from src.data.features import (build_features, classify_enso, feature_columns,
                               intensity)
from src.data.loaders import load_oni
from src.models.baseline import XGBoostForecaster
from src.models.evaluate import classification_accuracy, regression_metrics
from src.models.lstm import predict_lstm, train_lstm


def sequences_from_features(feats: pd.DataFrame, window: int) -> np.ndarray:
    # mesma janela que o XGBoost ve, em ordem cronologica, shape (n, window+1, 1)
    cols = [f"oni_lag_{lag}" for lag in range(window, 0, -1)] + ["oni"]
    seq = feats[cols].to_numpy(dtype=np.float32)
    return seq.reshape(seq.shape[0], seq.shape[1], 1)


def run_horizon(df, window, horizon, mcfg, el_nino, la_nina):
    feats = build_features(df, window, horizon, el_nino, la_nina)
    feats["target_date"] = feats["date"] + pd.DateOffset(months=horizon)

    X_tab = feats[feature_columns(window)].to_numpy(dtype=np.float32)
    X_seq = sequences_from_features(feats, window)
    y = feats["target"].to_numpy(dtype=np.float32)
    # persistencia: a previsao para +horizon e o ONI de hoje, sem alteracao
    persist = feats["oni"].to_numpy(dtype=np.float32)

    n_test = max(1, int(len(feats) * mcfg["test_fraction"]))
    split = len(feats) - n_test

    xgb = XGBoostForecaster(**mcfg["xgboost"]).fit(X_tab[:split], y[:split])
    pred_xgb = xgb.predict(X_tab[split:])

    lstm = train_lstm(X_seq[:split], y[:split], mcfg["lstm"], verbose=False)
    pred_lstm = predict_lstm(lstm, X_seq[split:])

    y_test = y[split:]
    pred_persist = persist[split:]

    def scores(pred):
        return {**regression_metrics(y_test, pred),
                "acuracia_classe": classification_accuracy(y_test, pred, el_nino, la_nina)}

    metrics = {"lstm": scores(pred_lstm), "xgboost": scores(pred_xgb),
               "persistencia": scores(pred_persist)}

    preds = pd.DataFrame({
        "horizonte": horizon,
        "data_base": feats["date"].iloc[split:].dt.strftime("%Y-%m").values,
        "data_previsao": feats["target_date"].iloc[split:].dt.strftime("%Y-%m").values,
        "oni_real": y_test,
        "pred_lstm": pred_lstm,
        "pred_xgb": pred_xgb,
        "pred_persist": pred_persist,
    })

    # projecao a partir do fim da serie (ainda sem valor real conhecido)
    oni_series = df["oni"].to_numpy(dtype=np.float32)
    live_lstm = round(float(predict_lstm(lstm, oni_series[-(window + 1):].reshape(1, window + 1, 1))[0]), 2)
    live_xgb = round(float(xgb.predict(X_tab[-1:])[0]), 2)
    live_persist = round(float(oni_series[-1]), 2)
    forecast_date = df["date"].max() + pd.DateOffset(months=horizon)
    live = {
        "data_previsao": f"{forecast_date:%Y-%m}",
        "lstm": {"oni": live_lstm, "estado": classify_enso(live_lstm, el_nino, la_nina),
                 "intensidade": intensity(live_lstm)},
        "xgboost": {"oni": live_xgb, "estado": classify_enso(live_xgb, el_nino, la_nina),
                    "intensidade": intensity(live_xgb)},
        "persistencia": {"oni": live_persist, "estado": classify_enso(live_persist, el_nino, la_nina),
                         "intensidade": intensity(live_persist)},
    }
    return metrics, preds, live, (lstm, xgb)


def main() -> None:
    dcfg, fcfg, mcfg = CONFIG["data"], CONFIG["features"], CONFIG["model"]
    window = fcfg["window"]
    horizons = fcfg["horizons"]
    el_nino, la_nina = dcfg["el_nino_threshold"], dcfg["la_nina_threshold"]

    df, source = load_oni(dcfg["oni_url"])
    print(f"{len(df)} meses de ONI ({source}), base {df['date'].max():%Y-%m} "
          f"(ONI atual {df['oni'].iloc[-1]:+.2f})")

    all_metrics, all_preds, all_live = {}, [], {}
    for h in horizons:
        metrics, preds, live, (lstm, xgb) = run_horizon(
            df, window, h, mcfg, el_nino, la_nina)
        all_metrics[str(h)] = metrics
        all_preds.append(preds)
        all_live[str(h)] = live

        print(f"\nhorizonte {h} meses  (previsao para {live['data_previsao']})")
        for name, m in metrics.items():
            print(f"  {name:>12}  rmse={m['rmse']:.3f}  mae={m['mae']:.3f}  "
                  f"r2={m['r2']:.3f}  acc={m['acuracia_classe']:.1%}")
        for name in ("lstm", "xgboost", "persistencia"):
            p = live[name]
            print(f"    -> {name:>12}: ONI {p['oni']:+.2f} ({p['estado']}, {p['intensidade']})")

        adir = resolve(CONFIG["artifacts"]["dir"])
        adir.mkdir(parents=True, exist_ok=True)
        torch.save(lstm.state_dict(), adir / f"lstm_h{h}.pt")
        xgb.model.save_model(str(adir / f"xgb_h{h}.json"))

    adir = resolve(CONFIG["artifacts"]["dir"])
    pd.concat(all_preds, ignore_index=True).to_csv(adir / "predictions.csv", index=False)
    with open(adir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metricas": all_metrics, "origem_dados": source,
                   "window": window}, f, ensure_ascii=False, indent=2)
    with open(adir / "forecast.json", "w", encoding="utf-8") as f:
        json.dump({"data_base": f"{df['date'].max():%Y-%m}",
                   "oni_atual": round(float(df["oni"].iloc[-1]), 2),
                   "horizontes": all_live}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()