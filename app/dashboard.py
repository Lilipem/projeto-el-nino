import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import CONFIG, resolve  # noqa: E402

ADIR = resolve(CONFIG["artifacts"]["dir"])
COLORS = {"El Nino": "#d9534f", "La Nina": "#4a90d9", "Neutro": "#7f8c8d"}
MODELOS = {"lstm": "LSTM", "xgboost": "XGBoost", "persistencia": "Persistencia"}


def read_json(name):
    path = ADIR / name
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_all():
    raw = resolve(CONFIG["data"]["raw_path"])
    df = pd.read_csv(raw, parse_dates=["date"]) if raw.exists() else None
    preds = ADIR / "predictions.csv"
    preds_df = pd.read_csv(preds) if preds.exists() else None
    return df, preds_df, read_json("forecast.json"), read_json("metrics.json")


st.set_page_config(page_title="Analisador de El Nino", layout="wide")

df, preds_df, forecast, metrics = load_all()

st.title("Analisador de El Nino")
st.caption("Previsao do Indice Oceanico Nino (ONI) com LSTM e XGBoost, comparadas a um "
           "baseline de persistencia.")

if forecast is None:
    st.warning("Sem artefatos. Rode `python -m src.data.build_dataset` e "
               "`python -m src.models.train`.")
    st.stop()

horizontes = sorted(forecast["horizontes"], key=int)
h = st.selectbox("Horizonte de previsao (meses)", horizontes,
                 index=min(1, len(horizontes) - 1))
hf = forecast["horizontes"][h]

st.subheader(f"Previsao para {hf['data_previsao']}  "
             f"(ONI atual: {forecast['oni_atual']:+.2f})")
cols = st.columns(3)
for col, key in zip(cols, MODELOS):
    p = hf[key]
    col.metric(MODELOS[key], f"{p['oni']:+.2f}",
               f"{p['estado']} ({p['intensidade']})", delta_color="off")

st.subheader("Historico do ONI")
if df is not None:
    d = CONFIG["data"]
    fig = go.Figure()
    fig.add_hrect(y0=d["el_nino_threshold"], y1=df["oni"].max() + 0.5,
                  fillcolor=COLORS["El Nino"], opacity=0.08, line_width=0)
    fig.add_hrect(y0=df["oni"].min() - 0.5, y1=d["la_nina_threshold"],
                  fillcolor=COLORS["La Nina"], opacity=0.08, line_width=0)
    fig.add_trace(go.Scatter(x=df["date"], y=df["oni"], mode="lines",
                             name="ONI", line=dict(color="#222", width=1.2)))
    fig.add_hline(y=d["el_nino_threshold"], line_dash="dash",
                  line_color=COLORS["El Nino"])
    fig.add_hline(y=d["la_nina_threshold"], line_dash="dash",
                  line_color=COLORS["La Nina"])
    fig.update_layout(height=360, margin=dict(t=20, b=20),
                      yaxis_title="anomalia ONI", xaxis_title="")
    st.plotly_chart(fig, use_container_width=True)

st.subheader(f"Modelos no conjunto de teste (horizonte {h} meses)")
mc1, mc2 = st.columns([1, 2])
if metrics is not None:
    hm = metrics["metricas"][h]
    rows = [{"modelo": MODELOS[name], "rmse": round(m["rmse"], 3),
             "mae": round(m["mae"], 3), "r2": round(m["r2"], 3),
             "acc classe": f"{m['acuracia_classe']:.1%}"}
            for name, m in hm.items()]
    mc1.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

if preds_df is not None:
    sub = preds_df[preds_df["horizonte"] == int(h)]
    x = pd.to_datetime(sub["data_previsao"], format="%Y-%m")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=x, y=sub["oni_real"], name="real",
                              line=dict(color="#222", width=2)))
    fig2.add_trace(go.Scatter(x=x, y=sub["pred_lstm"], name="LSTM",
                              line=dict(color="#e67e22", dash="dot")))
    fig2.add_trace(go.Scatter(x=x, y=sub["pred_xgb"], name="XGBoost",
                              line=dict(color="#16a085", dash="dot")))
    fig2.add_trace(go.Scatter(x=x, y=sub["pred_persist"], name="Persistencia",
                              line=dict(color="#aaaaaa", dash="dash")))
    fig2.update_layout(height=340, margin=dict(t=20, b=20),
                       yaxis_title="ONI", legend_orientation="h")
    mc2.plotly_chart(fig2, use_container_width=True)