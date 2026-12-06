# Estado V6A — 2026-09-13

**V6A corregida ejecutada y verificada. No es elegible para V6B: falla 3 de los 5 criterios congelados. VALIDATION 2024 y TEST 2025–2026 no se ejecutaron.**

## Corrida oficial corregida

- Run ID: `a7d65462-d58b-45f1-ab23-edf8a60df37b`.
- Inicio UTC: 2026-09-13 06:13:32.792679; fin UTC: 06:13:41.299754.
- Resultados: `C:\cTraderLogs\v6A\results_v6a_diagnostics\diag_v6a_20260913_061332_a7d65462`.
- Comando: `python -B run_diagnostics_v6a.py`, desde `C:\cTraderLogs\v6A`.
- Python 3.11.9; pandas 3.0.5; numpy 2.4.6.
- Una corrida completa corregida; cero fits, cero búsquedas de parámetros/thresholds.
- 39.334 señales OOS de DEVELOPMENT, entre 2017-08-30 17:00 UTC y 2023-12-29 11:00 UTC; 7 ventanas. Todas las ventanas de resultados terminan antes de 2024.
- Entradas: 49.404 H1 DEVELOPMENT, predicciones OOS V4A congeladas y 2.965.722 M1 de 2016–2023.

## Criterios predefinidos y decisión

| Criterio | Mínimo congelado | Resultado | Cumple |
|---|---:|---:|---|
| Seleccionadas confirmadas | 1.000 | 5.875 | Sí |
| Edge medio post-breakout | +0,20 ATR | −0,07048702456919836 ATR | No |
| Dominancia P(MFE > MAE) | 55% | 48,69787234042553% | No |
| Ventanas con edge medio positivo | 5/7 | 3/7 | No |
| MFE seleccionadas / MFE todas las confirmadas | 1,10× | 1,5607373978239265× | Sí |

`eligible_for_v6b=false`. Rechazos: `MIN_SELECTED_MEAN_EDGE_ATR`, `MIN_SELECTED_DOMINANCE_RATE`, `MIN_POSITIVE_EDGE_WINDOWS`.

No se cambia ningún criterio para aprobar la etapa. No se desarrolla ni ejecuta V6B en esta tarea. Cualquier futura hipótesis requerirá un protocolo nuevo previo a sus resultados; esta corrida permanece registrada como negativa. No se utiliza VALIDATION/TEST para rescatarla.

La selección sigue identificando magnitud: MFE medio 2,699564 ATR frente a 1,729672 ATR en todas las confirmadas. Sin embargo, MAE seleccionado es 2,770051 ATR, superior a MFE; el breakout especificado no produjo el edge direccional requerido. Esto no equivale a un cálculo de rentabilidad de estrategia.

## Diagnósticos adicionales

- Alta expansión: 6.060 señales; 5.875 confirmadas (96,9472%); 180 sin breakout; 5 ambiguas en la misma M1.
- Todas OOS: 36.432 confirmadas; 2.522 sin breakout; 335 sin datos M1 de confirmación; 43 ambiguas; 2 sin entrada posterior disponible.
- Retorno final medio seleccionado: −0,07230906722526362 ATR.
- Primer paso favorable +/-1 ATR: 49,05982905982906% sobre 5.850 casos resueltos; no se emplea como filtro adicional.

| WF | Seleccionadas | Confirmadas | Edge medio ATR | Dominancia |
|---|---:|---:|---:|---:|
| 0 | 790 | 764 | +0,006871 | 50,3927% |
| 1 | 1.291 | 1.240 | −0,285612 | 46,5323% |
| 2 | 1.115 | 1.082 | −0,196602 | 48,4288% |
| 3 | 927 | 904 | −0,118990 | 46,7920% |
| 4 | 796 | 779 | −0,109945 | 46,4698% |
| 5 | 717 | 694 | +0,328661 | 53,8905% |
| 6 | 424 | 412 | +0,273410 | 52,4272% |

## Corrección temporal y trazabilidad

El archivo presente al iniciar esta tarea aún carecía de la normalización explícita a nanosegundos. En pandas 3.0.5 los M1 se inferían como `datetime64[us, UTC]`; el motor comparaba sus enteros con `Timestamp.value` en ns. La corrida histórica `7c6fb3c0-1251-4cf1-b570-4f3ca4232c3b` tenía las 39.334 filas en `NO_M1_CONFIRMATION_DATA`. Se conserva intacta como corrida técnicamente inválida, no como rechazo económico/direccional.

Se respaldó el runner y se normalizaron M1, H1 y predicciones a `datetime64[ns, UTC]`. Se añadieron guardas del rango DEVELOPMENT, conteo de H1 y logs de unidades. La alineación usa H1 DEVELOPMENT. SHA256 confirma que configuración, protocolo, motor, datos y predicciones no cambiaron. Dataset y predicciones V6A son copias exactas de los originales V4A.

SHA256 runner antes: `14FCA17D5211D3315782B8B5D65698BE02E1DF0522D4F126F736172EC0A00ED9`.

SHA256 runner corregido: `645EF8DEC922CC677505B047F9FE3C4AD91FCAE97616D32D4079BC2A7DDF7E59`.

Pruebas previas PASS: reproducción del factor 1.000, conversión ns, LONG/SHORT sintéticos con entrada posterior, exclusión de doble toque, ausencia de breakout y frontera de confirmación. Preflight registrado antes de la corrida con filtros y hash del runner.

Verificación posterior PASS: lectura completa de los seis CSV/JSON/logs oficiales, recálculo independiente de todos los agregados por grupo y ventana, cinco filtros contrastados contra protocolo/preflight, coherencia de run IDs, cronología de señales/confirmaciones/entradas, fin de horizontes antes de 2024 y hashes. No se repitió la corrida para seleccionar resultados.

## Límites del diagnóstico conservados

- V6A no es backtest económico: no incorpora costes, spread, slippage, capital, sizing ni SL/TP.
- V4A mide diez barras H1 disponibles; V6A mide 600 minutos reloj desde el cierre. Difieren en cierres/gaps. Se conserva el protocolo V6A sin reinterpretarlo tras los resultados.
- Auditoría de datos: M1 reproduce exactamente OHLC de las 39.334 señales OOS. Hay 21.691 horizontes originales con menos de 600 M1 y 334 vacíos. El motor permite horizontes parciales; `post_minutes_available` es tiempo nominal, no número real de barras.
- Última señal: horizonte hasta 2023-12-29 22:00 UTC; último M1: 21:24 UTC. No se utilizaron datos de 2024 para completar ese horizonte.
- Las señales y sus horizontes pueden solaparse; los conteos no representan operaciones independientes.
- El CSV H1 fuente contiene más períodos; solo DEVELOPMENT interviene en fingerprints/alineación/diagnósticos. No se calcularon métricas ni entrenaron modelos de VALIDATION/TEST.

## Registro del proyecto

Auditoría y reproducibilidad: `C:\cTraderLogs\v6A\audit\correction_20260913`.

- `historical_state.md`: reconstrucción V4A/V4B/V5A/V5B con fuentes, modelos, criterios y métricas.
- `decision_before_run.md`: decisiones y filtros antes de la corrida corregida.
- `run_diagnostics_v6a.before.py` y `runner_correction.diff`: respaldo y cambios.
- `source_snapshot`: scripts/configuración/protocolo/README de la corrida corregida.
- `hashes_before.json`, `preflight.json`, `verification.json`: linaje, pruebas y comparación automática de resultados.
- `preflight_v6a.py`, `verify_outputs_v6a.py`: verificaciones reproducibles.
- `preflight.log`, `execution_console.log`: registro de pruebas y ejecución.
- `experiment_record.json`, `manifest_sha256.json`: configuración, decisión y hashes del registro.

Todas las escrituras de esta tarea permanecen dentro de `C:\cTraderLogs`.
