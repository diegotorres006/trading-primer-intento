V5A - MULTI-TIMEFRAME DIRECTIONAL FEATURES
=========================================

OBJETIVO
--------
V4A demostro que las 57 features H1 predicen magnitud futura (UP/DOWN excursion),
pero V4B demostro que no predicen direccion (directional bias).
V5A cambia SOLO las features. Target, modelo, Walk-Forward y filtros son identicos a V4B.

FUENTE
------
Copiar desde C:\cTraderLogs\v4A\:
  dataset_v4a.csv

No se necesita ejecutar V4B para preparar V5A.

ESTRUCTURA
----------
C:\cTraderLogs\v5A\
  dataset_v4a.csv
  config_v5a.py
  feature_engineering_v5a.py
  prepare_dataset_v5a.py
  run_diagnostics_v5a.py
  frozen_directional_model_v5a.json
  README_V5A.txt

FEATURES
--------
57 H1 originales
16 H4 (solo barras H4 ya cerradas al cierre de la H1 de señal)
18 D1 (solo D1 ya cerrado al cierre de la H1 de señal)
17 estructura diaria/semanal/sesiones UTC causal
TOTAL = 108

La H1 con timestamp t se evalua al cierre t+1h. Una barra H4/D1 solo puede usarse si
su available_time <= ese cierre. El preparador audita esta condicion.

SESIONES UTC
------------
Asia:   23:00-07:59
London: 08:00-15:59
NY:     13:00-20:59

Para high/low de sesion se usa solo informacion observada hasta la H1 actual.
Fuera de la sesion se conserva causalmente la ultima sesion conocida.

TARGET CONGELADO
----------------
target_directional_bias_10_atr = UP_EXCURSION - DOWN_EXCURSION

MODELO CONGELADO
----------------
XGBRegressor
learning_rate=0.01
max_depth=3
n_estimators=200
subsample=0.8
objective=reg:squarederror

FILTROS CONGELADOS (identicos V4B)
----------------------------------
Spearman >= 0.10
Pearson >= 0.10
Spearman positivo >= 5/7 WF
q90 actual bias >= +0.50 ATR
q10 actual bias <= -0.50 ATR
spread >= 1.00 ATR
monotonicidad >= 0.70

EJECUCION
---------
1) python prepare_dataset_v5a.py
2) python run_diagnostics_v5a.py

El diagnostico realiza 7 fits. VALIDATION 2024 y TEST 2025-2026 permanecen sin ejecutar.

RESULTADOS
----------
results_v5a_diagnostics\diag_v5a_...\
  analysis_system_v5a.log
  walk_forward_diagnostics_v5a.csv
  oos_predictions_v5a.csv
  train_percentile_bins_v5a.csv
  feature_importance_v5a.csv
  selected_directional_model_v5a.json
  execution_metadata_v5a.json
