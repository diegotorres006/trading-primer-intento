V4B - DIRECT DIRECTIONAL BIAS DIAGNOSTICS

OBJETIVO
V4B prueba si las 57 features H1 pueden predecir directamente que lado dominara el movimiento futuro.
No es un backtest y no usa SL, TP, spread, slippage, comisiones ni position sizing.

TARGET
    target_directional_bias_10_atr = UP_EXCURSION - DOWN_EXCURSION

Interpretacion:
    bias > 0  -> dominancia alcista
    bias < 0  -> dominancia bajista
    bias ~ 0  -> movimiento equilibrado / sin dominancia clara

FUENTE
Copiar desde C:\cTraderLogs\v4A\:
    dataset_v4a.csv
    dataset_v4a_audit.json

ESTRUCTURA
C:\cTraderLogs\v4B\
    dataset_v4a.csv
    dataset_v4a_audit.json
    config_v4b.py
    trading_logic_v4b.py
    prepare_dataset_v4b.py
    run_diagnostics_v4b.py
    frozen_directional_model.json
    README_V4B.txt

PASO 1
    cd C:\cTraderLogs\v4B
    python prepare_dataset_v4b.py

Debe generar:
    dataset_v4b.csv
    dataset_v4b_audit.json

PASO 2
    python run_diagnostics_v4b.py

WALK FORWARD
    Initial train = 10000
    OOS raw = 6000,6000,6000,6000,6000,6000,3404
    Purge = 10 barras en train y OOS
    OOS evaluado = 5990,5990,5990,5990,5990,5990,3394
    Expanding training
    Shuffle = False

MODELO CONGELADO
    XGBRegressor
    learning_rate = 0.01
    max_depth = 3
    n_estimators = 200
    subsample = 0.8
    objective = reg:squarederror

TOTAL FITS
    1 modelo x 7 ventanas = 7 fits

CRITERIOS PREDECLARADOS
    OOS rows >= 30000
    Spearman >= 0.10
    Pearson >= 0.10
    Spearman positivo >= 5/7 ventanas
    TRAIN-q90 actual bias >= +0.50 ATR
    TRAIN-q10 actual bias <= -0.50 ATR
    Top-bottom spread >= 1.00 ATR
    Monotonicidad bins >= 0.70

SALIDAS
results_v4b_diagnostics\diag_v4b_...\
    analysis_system_v4b.log
    walk_forward_diagnostics_v4b.csv
    oos_predictions_v4b.csv
    train_percentile_bins_v4b.csv
    selected_directional_model_v4b.json
    execution_metadata_v4b.json

VALIDATION 2024 y TEST 2025-2026 permanecen bloqueados.
