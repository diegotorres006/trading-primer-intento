V3C - EXPECTED R DIAGNOSTICS

Objetivo
--------
V3C no hace backtest de cartera y no busca thresholds ni hiperparametros.
Su unica pregunta es si las 57 features pueden ordenar oportunidades por realized R neto.

Se mantiene congelado:
- EURUSD H1
- senal en close[t]
- entrada open[t+1]
- SL 1.5 ATR
- TP 4 ATR
- horizonte 10 H1
- spread 0.5 pips total
- slippage 0.2 pips adverso por ejecucion
- comision 0.000035 notional por lado
- mismas 57 features
- DEVELOPMENT 2016-2023
- VALIDATION 2024 reservada
- TEST 2025-2026 reservado
- WF expanding 10000 / 6000 / 6000 / parcial >=3000
- purge 10 barras en TRAIN y en OOS

Cambio unico
------------
V3/V3B aprendian P(TP antes de SL).
V3C aprende target_realized_r_long_10 y target_realized_r_short_10.
El target es el R neto exacto de una operacion hipotetica iniciada en cada barra:
TP/SL/gaps/same-bar conservador/TIME_EXIT y costes incluidos.

Modelos
-------
No hay grid search.
Se reutiliza la complejidad seleccionada en Stage A:
LONG:  lr=.01 depth=3 n=200 subsample=.8
SHORT: lr=.01 depth=3 n=100 subsample=.8
Objetivo XGBoost: reg:squarederror
Total esperado: 14 fits = 2 direcciones x 7 ventanas.

Criterios predeclarados por direccion
-------------------------------------
- OOS rows >= 30000
- Spearman(predicted R, realized R) >= 0.05
- TRAIN-percentile >=90 seleccionado: >=300 filas
- mean realized R del TRAIN q90 >= 0.00R
- spread top-bottom >= 0.10R
- monotonicidad de bins >= 0.50
- q90 mean R positivo en >=4/7 ventanas
- Spearman positivo en >=4/7 ventanas

Importante: los percentiles OOS se calculan contra la distribucion de scores TRAIN,
no contra la propia ventana OOS. Esto evita usar el futuro para fijar el top 10%.

Estructura
----------
C:\cTraderLogs\v3C\
    dataset_v3.csv
    dataset_v3_audit.json
    config_v3c.py
    trading_logic_v3c.py
    prepare_dataset_v3c.py
    run_diagnostics_v3c.py
    frozen_regression_models.json
    README_V3C.txt

Paso 1
------
python prepare_dataset_v3c.py

Genera:
- dataset_v3c.csv
- dataset_v3c_audit.json

Paso 2
------
Revisar dataset_v3c_audit.json antes de entrenar.

Paso 3
------
python run_diagnostics_v3c.py

Genera:
results_v3c_diagnostics\diag_v3c_...\
    analysis_system_v3c.log
    walk_forward_diagnostics_v3c.csv
    oos_predictions_v3c.csv
    train_percentile_bins_v3c.csv
    selected_directions_v3c.json
    execution_metadata_v3c.json

No ejecutar ningun backtest V3D ni abrir VALIDATION 2024 antes de revisar V3C.
