V6A — Expansion + Breakout Confirmation Diagnostics
===================================================

OBJETIVO
--------
V6A deja de intentar predecir BUY/SELL con ML. Reutiliza la unica senal robusta encontrada:
la prediccion OOS de magnitud de V4A (UP/DOWN excursion), y deja que el precio revele la
direccion mediante un breakout M1 posterior a la senal.

IMPORTANTE
----------
- V6A NO entrena modelos nuevos: 0 fits.
- V6A NO es un backtest economico.
- No hay SL, TP, capital, comision, spread, slippage ni position sizing.
- 2024 y 2025-2026 permanecen sin ejecutar.
- No se buscan thresholds.

ARCHIVOS DE ENTRADA
-------------------
Copiar a C:\cTraderLogs\v6A\:

1) dataset_v4a.csv
   Desde C:\cTraderLogs\v4A\dataset_v4a.csv

2) oos_predictions_v4a.csv
   Desde la carpeta oficial de resultados V4A:
   C:\cTraderLogs\v4A\results_v4a_diagnostics\diag_v4a_...\oos_predictions_v4a.csv

3) EURUSD_M1_2016_2023.csv
   El archivo real exportado desde cTrader (2,965,722 filas aprox.).
   Tambien se acepta .csv.txt.

4) config_v6a.py
5) breakout_engine_v6a.py
6) run_diagnostics_v6a.py
7) frozen_protocol_v6a.json

PROTOCOLO CONGELADO
-------------------
Seleccion de expansion:
    high_expansion = max(train_percentile_up, train_percentile_down) >= 0.90

No se calcula q90 sobre OOS. Los percentiles vienen ya de TRAIN en V4A.

Confirmacion:
    Senal H1 t cierra en timestamp[t]+1h.
    Desde ese momento observamos M1 durante 120 minutos.
    Si rompe primero High[t] -> LONG.
    Si rompe primero Low[t]  -> SHORT.
    Si una misma M1 toca High y Low -> AMBIGUOUS, se excluye.

Entrada diagnostica:
    Open del siguiente M1 disponible despues de la M1 que confirma el breakout.

Esto evita usar el high/low completo de la misma M1 como si conocieramos el orden intraminuto.

Horizonte:
    El horizonte original sigue terminando 10 horas despues del cierre de la senal H1.
    Si la confirmacion tarda, simplemente queda menos tiempo post-breakout.

METRICAS
--------
- confirmation_rate
- post_mfe_atr
- post_mae_atr
- post_edge_atr = MFE - MAE
- dominance_rate = P(MFE > MAE)
- final_return_atr
- first_1atr_success_rate (diagnostico simetrico +/-1 ATR)
- MFE lift del grupo high-expansion vs todas las confirmaciones
- estabilidad por las 7 ventanas WF

FILTROS PREDECLARADOS
---------------------
Para justificar V6B:
- selected confirmed rows >= 1000
- mean post edge >= +0.20 ATR
- dominance rate >= 55%
- mean edge positivo >= 5/7 ventanas
- mean MFE high-expansion / mean MFE all-confirmed >= 1.10x

EJECUCION
---------
cd C:\cTraderLogs\v6A
python run_diagnostics_v6a.py

SALIDAS
-------
results_v6a_diagnostics\diag_v6a_...\
    analysis_system_v6a.log
    breakout_events_v6a.csv
    expansion_selection_diagnostics_v6a.csv
    walk_forward_diagnostics_v6a.csv
    summary_v6a.json
    execution_metadata_v6a.json

SUBIR ESOS 6 ARCHIVOS.
