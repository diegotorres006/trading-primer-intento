V5B - M1 INTRABAR MICROSTRUCTURE DIRECTIONAL FEATURES
=====================================================

OBJETIVO
--------
V5B mantiene congelados target, modelo, Walk-Forward y filtros de V5A.
El unico cambio metodologico es agregar 50 features M1 causales a las 108 features V5A.

Target:
    target_directional_bias_10_atr
    = target_up_excursion_10_atr - target_down_excursion_10_atr

Modelo congelado:
    XGBRegressor
    learning_rate = 0.01
    max_depth = 3
    n_estimators = 200
    subsample = 0.8
    objective = reg:squarederror

No se ejecuta VALIDATION 2024 ni TEST 2025-2026.
No hay backtest economico, SL, TP, costes, busqueda de thresholds ni hyperparameter search.

ARCHIVOS NECESARIOS
-------------------
Crear:
    C:\cTraderLogs\v5B\

Copiar dentro:
    1) C:\cTraderLogs\v5A\dataset_v5a.csv
    2) C:\cTraderLogs\v5B\EURUSD_M1_2016_2023.csv

Si el exportador de cTrader dejo la extension .csv.txt, el preparador tambien la reconoce.
No abrir y guardar el M1 con Excel: tiene ~2.96 millones de filas.

Agregar los archivos del paquete:
    config_v5b.py
    microstructure_features_v5b.py
    prepare_dataset_v5b.py
    run_diagnostics_v5b.py
    frozen_directional_model_v5b.json
    README_V5B.txt

FEATURES
--------
V5A congeladas: 108
    H1 base: 57
    H4: 16
    D1: 18
    Session: 17

M1 nuevas: 50
Total V5B: 158

El bloque M1 usa SOLO las barras M1 que forman la H1 de señal t:
    [timestamp_H1[t], timestamp_H1[t] + 1 hora)

La ultima M1 utilizada es anterior/al cierre de la H1 t.
Nunca se usan M1 de la H1 t+1, donde ocurre la entrada open[t+1].

Familias M1:
    - momentum 5/15/30/60 min
    - first-half / second-half momentum
    - acceleration de momentum
    - bullish/bearish/doji ratios
    - total path y path efficiency
    - signed efficiency
    - realized volatility y volatility acceleration
    - rango intrahora
    - ubicacion del cierre
    - momento temporal del high y low
    - secuencia low-before-high
    - max bullish/bearish run
    - distribucion relativa del TickVolume
    - volume concentration / entropy
    - last-5 / last-15 volume share
    - volume acceleration
    - bullish/bearish volume imbalance
    - correlacion retorno-volumen
    - wick rejection ponderado por volumen
    - high-zone / low-zone volume share
    - close vs VWAP proxy M1
    - volume-weighted signed pressure
    - late pressure
    - reversal rate
    - last-15 range expansion

PASO 1 - PREPARAR DATASET
-------------------------
PowerShell:
    cd C:\cTraderLogs\v5B
    python prepare_dataset_v5b.py

El M1 se procesa por chunks de 250,000 filas; no se carga completo en RAM.
Puede tardar varios minutos porque se reconstruyen decenas de miles de horas M1.

El preparador crea:
    dataset_v5b.csv
    dataset_v5b_audit.json

Auditorias obligatorias:
    - dataset V5A: 65,877 filas
    - fingerprint V3: LONG=3672 / SHORT=3739
    - target bias = UP-DOWN, error 0
    - M1 DEVELOPMENT match >= 98%
    - ninguna M1 posterior al cierre de la H1 de señal
    - >=95% de H1 auditadas con OHLC reconstruido M1 dentro de 1 pip

No se exige que todas las H1 tengan exactamente 60 barras M1. Aperturas/cierres de mercado,
feriados o minutos sin ticks pueden producir horas parciales. m1_count y m1_coverage_ratio
quedan como features, y XGBoost puede manejar NaN en otras features M1 cuando falte informacion.

PASO 2 - DIAGNOSTICO WALK-FORWARD
---------------------------------
Solo si prepare_dataset_v5b.py termina sin errores:
    python run_diagnostics_v5b.py

Walk-Forward congelado:
    TRAIN inicial = 10,000
    OOS raw = 6000,6000,6000,6000,6000,6000,3404
    purge = 10
    OOS evaluado = 5990,5990,5990,5990,5990,5990,3394

Total:
    1 modelo x 7 ventanas = 7 fits

FILTROS CONGELADOS
------------------
    OOS rows >= 30,000
    Spearman >= 0.10
    Pearson >= 0.10
    positive Spearman windows >= 5/7
    TRAIN-q90 actual bias >= +0.50 ATR
    TRAIN-q10 actual bias <= -0.50 ATR
    top-bottom spread >= 1.00 ATR
    bin monotonicity >= 0.70

No cambiar estos filtros despues de ver V5B.

RESULTADOS
----------
Se crea:
    results_v5b_diagnostics\diag_v5b_XXXXXXXX\

Archivos:
    analysis_system_v5b.log
    walk_forward_diagnostics_v5b.csv
    oos_predictions_v5b.csv
    train_percentile_bins_v5b.csv
    feature_importance_v5b.csv
    feature_group_importance_v5b.csv
    selected_directional_model_v5b.json
    execution_metadata_v5b.json

Subir esos 8 archivos para el analisis oficial.

IMPORTANTE
----------
El M1 disponible termina en 2023. Esto es intencional para V5B DEVELOPMENT.
Las filas 2024-2026 del dataset final no tienen microfeatures M1 y NO se ejecutan.
Si V5B supera DEVELOPMENT, se exportara M1 2024 de forma separada antes de ejecutar VALIDATION,
sin inspeccionar 2025-2026.
