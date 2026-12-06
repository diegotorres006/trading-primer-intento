V4A - EXCURSION MODELING (MFE / MAE)
====================================

OBJETIVO
--------
Comprobar si las 57 features H1 pueden predecir la magnitud de la excursion futura del precio sin imponer SL, TP ni costes.

FUENTE
------
Copiar desde V3 corregida:
- dataset_v3.csv
- dataset_v3_audit.json

El dataset debe tener el fingerprint DEVELOPMENT:
- target_tp_before_sl_long_10 positivos = 3672
- target_tp_before_sl_short_10 positivos = 3739

TARGETS
-------
Referencia de entrada: open[t+1]
Horizonte: t+1 ... t+10
Normalizacion: ATR[t]

UP_EXCURSION = max(high futuro - entry, 0) / ATR[t]
DOWN_EXCURSION = max(entry - low futuro, 0) / ATR[t]

Identidades:
MFE_LONG  = UP_EXCURSION
MAE_SHORT = UP_EXCURSION
MFE_SHORT = DOWN_EXCURSION
MAE_LONG  = DOWN_EXCURSION

Por esta razon se entrenan 2 modelos, no 4 redundantes.

NO SE USA EN V4A
----------------
- Stop Loss
- Take Profit
- Spread
- Slippage
- Comisiones
- Position sizing
- Profit Factor
- Sharpe
- Retorno mensual
- VALIDATION 2024
- TEST 2025-2026

WALK FORWARD
------------
TRAIN inicial: 10000
OOS raw: 6000,6000,6000,6000,6000,6000,3404
Purge: 10 barras al final de TRAIN y OOS
OOS evaluado: 5990,5990,5990,5990,5990,5990,3394
Expanding train. Sin shuffle.

MODELOS
-------
Dos XGBRegressor congelados, uno para UP y otro para DOWN:
learning_rate=0.01
max_depth=3
n_estimators=200
subsample=0.8
objective=reg:squarederror

Total esperado: 14 fits.

CRITERIOS PREDECLARADOS POR TARGET
---------------------------------
rows OOS >= 30000
Spearman >= 0.10
Top-decile lift >= 1.20
Top-bottom spread >= 0.50 ATR
Monotonicidad bins >= 0.70
Spearman positivo >= 5/7 ventanas
Top decile por encima de la media >= 5/7 ventanas

EJECUCION
---------
1) python prepare_dataset_v4a.py
2) revisar dataset_v4a_audit.json
3) python run_diagnostics_v4a.py

RESULTADOS
----------
results_v4a_diagnostics/diag_v4a_.../
- analysis_system_v4a.log
- walk_forward_diagnostics_v4a.csv
- oos_predictions_v4a.csv
- train_percentile_bins_v4a.csv
- directional_bias_diagnostics_v4a.csv
- selected_excursion_models_v4a.json
- execution_metadata_v4a.json

DIRECTIONAL BIAS
----------------
Se calcula como diagnostico adicional:
predicted_bias = predicted_UP - predicted_DOWN
actual_bias = actual_UP - actual_DOWN

No se usa como filtro ni para seleccionar un threshold en V4A.
