"""Baixa o ONI e salva a serie bruta. Uso: python -m src.data.build_dataset

Mostra tambem a distribuicao de classes para cada horizonte configurado. As features
usadas no treino sao remontadas em src/models/train.py conforme o horizonte.
"""
from __future__ import annotations

from src.config import CONFIG, resolve
from src.data.features import build_features
from src.data.loaders import load_oni


def main() -> None:
    dcfg = CONFIG["data"]
    fcfg = CONFIG["features"]

    df, source = load_oni(dcfg["oni_url"])
    print(f"{len(df)} meses de ONI ({source}), de {df['date'].min():%Y-%m} "
          f"a {df['date'].max():%Y-%m}")

    raw_path = resolve(dcfg["raw_path"])
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(raw_path, index=False)

    for h in fcfg["horizons"]:
        feats = build_features(df, fcfg["window"], h,
                               dcfg["el_nino_threshold"], dcfg["la_nina_threshold"])
        counts = feats["target_class"].value_counts()
        resumo = "  ".join(f"{cls}={n}" for cls, n in counts.items())
        print(f"horizonte {h}: {len(feats)} linhas  ({resumo})")


if __name__ == "__main__":
    main()