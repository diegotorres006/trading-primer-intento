V3B - DEVELOPMENT ECONOMIC BACKTEST
=================================

Objetivo
--------
Convertir la señal predictiva de V3 Stage A en una regla economica fija, sin volver a buscar hiperparametros, thresholds, SL/TP o regimenes.

Regla congelada antes del backtest
----------------------------------
- DEVELOPMENT exclusivamente: 2016-01-26 a 2023-12-31.
- VALIDATION 2024: NO se ejecuta.
- TEST 2025-2026: NO se ejecuta.
- LONG XGBoost: learning_rate=0.01, max_depth=3, n_estimators=200, subsample=0.8.
- SHORT XGBoost: learning_rate=0.01, max_depth=3, n_estimators=100, subsample=0.8.
- 7 ventanas Walk-Forward expanding: 6000 x 6 + 3404.
- Purge de 10 barras al final de cada TRAIN.
- Para cada direccion se calcula q90 usando SOLO scores del TRAIN de esa ventana.
- LONG habilitado si score LONG >= q90 LONG TRAIN.
- SHORT habilitado si score SHORT >= q90 SHORT TRAIN.
- Si ambos superan q90, gana el que tenga mayor percentil empirico respecto a su propia distribucion TRAIN.
- Maximo una posicion abierta.
- Senal en cierre t; entrada en open[t+1].
- SL = 1.5 ATR(t).
- TP = 4.0 ATR(t).
- Horizonte maximo = 10 H1.
- Si no toca ninguna barrera, salida en close[t+10].
- Si SL y TP ocurren en la misma vela, SL primero.
- Spread total = 0.5 pips.
- Slippage adverso = 0.2 pips por ejecucion.
- Comision = 0.000035 del notional por lado.
- Capital inicial = 10,000.
- Riesgo = 1% de equity por operacion.

Filtros Stage B fijados antes de ver resultados
-----------------------------------------------
- Trades >= 100
- Profit Factor >= 1.20
- Sharpe diario anualizado >= 1.00
- Expectancy R >= 0.05
- Max Drawdown <= 15%
- Ventanas WF positivas >= 55%

El objetivo de 2% mensual NO es un filtro de seleccion. Se reporta solo como diagnostico.

Estructura de carpeta
---------------------
C:\cTraderLogs\v3B\
  dataset_v3.csv
  dataset_v3_audit.json
  config_v3b.py
  trading_logic_v3b.py
  run_backtest_v3b.py
  stage_a_frozen_models.json
  README_V3B.txt

IMPORTANTE: dataset_v3.csv debe ser la version CORREGIDA, con DEVELOPMENT:
- LONG positivos = 3672
- SHORT positivos = 3739
El script se detiene automaticamente si detecta la version anterior.

Ejecucion
---------
cd C:\cTraderLogs\v3B
python run_backtest_v3b.py

Archivos generados
------------------
results_v3b/run_v3b_.../
  analysis_system_v3b.log
  walk_forward_metrics_v3b.csv
  thresholds_v3b.csv
  trades_v3b.csv
  monthly_returns_v3b.csv
  summary_v3b.json
  execution_metadata_v3b.json

Decision
--------
Si passed_stage_b=false: no tocar 2024; revisar/rechazar esta regla economica sin bajar filtros.
Si passed_stage_b=true: congelar V3B y preparar una evaluacion unica sobre VALIDATION 2024.
