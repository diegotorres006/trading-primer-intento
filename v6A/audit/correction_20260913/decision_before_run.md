# Registro previo a la corrida corregida V6A — 2026-09-13

Autorización: ejecutar únicamente DEVELOPMENT 2016–2023; no ejecutar VALIDATION 2024 ni TEST 2025–2026. No entrenar modelos ni buscar thresholds. No crear una siguiente versión en este paso.

## Estado encontrado

- Carpetas localizadas: v4A, v4B, v5A, v5B y v6A en C:\cTraderLogs.
- Corrida V6A existente: diag_v6a_20260912_180503_7c6fb3c0, 39.334 OOS, 6.060 seleccionadas, cero confirmaciones. Resultado técnicamente inválido por unidades temporales, no evidencia de ausencia de señal.
- El runner encontrado no incluía el fix descrito: `pd.to_datetime(..., utc=True)` seguido de `astype('int64')` genera microsegundos en pandas 3.0.5; el motor emplea `Timestamp.value`, nanosegundos. Reproducción sintética: 1451858700000000 frente a 1451858700000000000.
- SHA256 demuestra que dataset_v4a.csv y oos_predictions_v4a.csv de V6A son copias exactas de los originales V4A. Se conservan hashes previos de entradas, protocolo, motor y configuración.

## Corrección técnica autorizada

Se respalda el runner original como run_diagnostics_v6a.before.py. Se normalizan M1, H1 y OOS a datetime64[ns, UTC]. Se añaden guardas del rango DEVELOPMENT, conteo de 49.404 H1 y logs de unidades/rango; el merge de señales usa únicamente H1 DEVELOPMENT. No se modifican config_v6a.py, frozen_protocol_v6a.json, breakout_engine_v6a.py, datos ni predicciones.

El dataset H1 fuente contiene otros períodos. Solo se usa la máscara DEVELOPMENT para los fingerprints y para alinear señales; no se calculan métricas de VALIDATION/TEST. El M1 suministrado es exclusivamente 2016–2023. Las pruebas previas comprueban que ningún horizonte de señales OOS alcance 2024.

## Protocolo y decisión congelados antes de observar resultados corregidos

- Selección: max(percentil TRAIN UP, percentil TRAIN DOWN) >= 0,90, a partir de OOS V4A congelado.
- Confirmación posterior al cierre H1 durante 120 minutos; entrada al Open del siguiente M1 disponible; doble toque en la misma M1 excluido.
- Horizonte de diagnóstico: 600 minutos reloj desde cierre H1; primer paso simétrico +/-1 ATR solo diagnóstico.
- Cinco filtros conjuntos para elegibilidad V6B: >=1.000 seleccionadas confirmadas; edge medio >=0,20 ATR; dominancia >=0,55; edge positivo en >=5/7 ventanas; MFE seleccionadas / MFE todas las confirmadas >=1,10.
- Resultado negativo de cualquier filtro implica no justificar V6B bajo este protocolo. No se ajustarán filtros ni selección tras ver la corrida. Aun si todos pasan, no se ejecutará una siguiente versión ni VALIDATION/TEST en esta tarea.

## Limitaciones conocidas antes de resultados

V4A etiqueta 10 barras H1 disponibles y V6A evalúa 600 minutos reloj: los horizontes difieren ante fines de semana/gaps. Se conserva la definición explícita V6A. V6A no es backtest económico: no incorpora spread, comisiones, slippage, SL/TP, capital ni sizing. Las observaciones pueden solaparse. El motor permite datos parciales antes del fin nominal y la columna post_minutes_available mide tiempo nominal, no cantidad real de barras. No se introducen filtros de cobertura nuevos después de resultados.

## Ejecución prevista

1. `python -B audit/correction_20260913/preflight_v6a.py` desde C:\cTraderLogs\v6A.
2. Si pasa: `python -B run_diagnostics_v6a.py` una vez, resultados en un directorio nuevo.
3. Leer automáticamente los seis artefactos de salida; recalcular los cinco filtros desde eventos y contrastar CSV/JSON/logs. Registrar decisión, versiones y hashes finales.
