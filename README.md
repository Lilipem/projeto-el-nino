# Analisador de El Niño

Previsão do Índice Oceânico Niño (ONI) com uma LSTM e um baseline XGBoost, em vários
horizontes (1, 3 e 6 meses) e comparados a um baseline de persistência.

O ONI é o indicador que a NOAA usa para monitorar o El Niño / La Niña. No Brasil, o
El Niño costuma trazer mais chuva e enchentes no Sul e seca no Norte/Nordeste; a
La Niña faz o contrário. Prever o ONI alguns meses à frente ajuda a antecipar esses
impactos.

## Dados

ONI mensal da NOAA (Niño 3.4), de 1950 até hoje:
https://www.cpc.ncep.noaa.gov/data/indices/oni.ascii.txt

O download é automático. Sem internet, um gerador sintético cobre o pipeline offline.

## Rodando

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  
pip install -r requirements.txt

python -m src.data.build_dataset            
python -m src.models.train                  # treina LSTM e XGBoost, salva os artefatos
python -m streamlit run app/dashboard.py     # dashboard
```

## Estrutura

```
src/
  data/     download do ONI, features, rótulos
  models/   XGBoost, LSTM e treino/avaliação
app/
  dashboard.py
```