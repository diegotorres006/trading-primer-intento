# Estado histórico EURUSD: V4A–V5B y contexto V6A

Fecha de revisión: 2026-09-13. Alcance: lectura de los archivos presentes dentro de `C:\cTraderLogs`. No se ejecutaron modelos ni evaluaciones de VALIDATION/TEST para esta auditoría. La única escritura de esta subtarea es este informe. No se encontró `AGENTS.md` dentro de `C:\cTraderLogs` mediante búsqueda recursiva, incluyendo archivos ocultos.

## Dictamen histórico

Los resultados archivados respaldan señal OOS de magnitud de excursión en V4A UP y DOWN. Los tres experimentos direccionales V4B, V5A y V5B no cumplen sus filtros congelados: solo superan el mínimo de observaciones; fallan los siete filtros de señal. V5A y V5B cambian exclusivamente el conjunto de features respecto de su etapa anterior. No corresponde ajustar retrospectivamente sus thresholds ni reinterpretar la importancia de features como evidencia de señal direccional.

| Etapa | Features | Fits archivados | Observaciones OOS por target | Spearman OOS | Pearson OOS | Ventanas Spearman positivas | Elegible |
|---|---:|---:|---:|---:|---:|---:|---|
| V4A UP_EXCURSION | 57 | 7 | 39334 | 0.3100280321733645 | 0.32595601199973717 | 7/7 | Sí |
| V4A DOWN_EXCURSION | 57 | 7 | 39334 | 0.3863726286327834 | 0.38369831944830185 | 7/7 | Sí |
| V4B DIRECTIONAL_BIAS | 57 | 7 | 39334 | -0.002086540902086007 | -0.01222795546645942 | 4/7 | No |
| V5A DIRECTIONAL_BIAS | 108 | 7 | 39334 | 0.004879956952402357 | -0.0018745476977447657 | 4/7 | No |
| V5B DIRECTIONAL_BIAS | 158 | 7 | 39334 | 0.004513291497576708 | -0.001344457286949031 | 4/7 | No |

## Separación temporal y walk-forward

Las cuatro configuraciones definen estos límites UTC:

| Partición | Inicio configurado | Fin configurado |
|---|---|---|
| DEVELOPMENT | 2016-01-26 01:00:00 | 2023-12-31 23:59:59 |
| VALIDATION | 2024-01-01 00:00:00 | 2024-12-31 23:59:59 |
| TEST | 2025-01-01 00:00:00 | 2026-08-25 18:00:00 |

Los datasets preparados contienen 65877 filas en total. DEVELOPMENT contiene 49404 H1 y 49394 después de quitar las 10 últimas filas para auditoría de targets en la frontera. El fingerprint heredado de V3 corregida es LONG=3672 positivos y SHORT=3739 positivos dentro de DEVELOPMENT purgado.

Los scripts `run_diagnostics_*.py` cargan el dataset completo y luego filtran DEVELOPMENT explícitamente antes de construir las ventanas, entrenar o generar OOS. Los CSV OOS archivados de las cuatro etapas cubren exactamente de `2017-08-30 17:00:00+00:00` a `2023-12-29 11:00:00+00:00`. El CSV V4A tiene 78668 filas porque almacena UP y DOWN en formato largo: 39334 para cada target. Los otros tres tienen 39334 filas cada uno.

Protocolo común: TRAIN inicial raw=10000; expanding train; sin shuffle; pasos de 6000; OOS raw=6000,6000,6000,6000,6000,6000,3404; purga de 10 barras al final de cada TRAIN y OOS. TRAIN efectivo=9990,15990,21990,27990,33990,39990,45990. OOS efectivo=5990,5990,5990,5990,5990,5990,3394.

| WF | Inicio OOS UTC | Fin OOS UTC | TRAIN efectivo | OOS efectivo |
|---:|---|---|---:|---:|
| 0 | 2017-08-30 17:00:00 | 2018-08-17 06:00:00 | 9990 | 5990 |
| 1 | 2018-08-17 17:00:00 | 2019-08-06 07:00:00 | 15990 | 5990 |
| 2 | 2019-08-06 18:00:00 | 2020-07-23 07:00:00 | 21990 | 5990 |
| 3 | 2020-07-23 18:00:00 | 2021-07-12 09:00:00 | 27990 | 5990 |
| 4 | 2021-07-12 20:00:00 | 2022-06-27 09:00:00 | 33990 | 5990 |
| 5 | 2022-06-27 20:00:00 | 2023-06-13 14:00:00 | 39990 | 5990 |
| 6 | 2023-06-14 01:00:00 | 2023-12-29 11:00:00 | 45990 | 3394 |

Los logs y metadatos de las cuatro corridas declaran `development_only=true`, `validation_executions=0` y `test_executions=0`. La evidencia se complementa con el filtrado en los scripts y los rangos de los CSV. Las palabras `val` y `WF_VALIDATION_SIZE` en estos scripts se refieren a los bloques OOS internos de DEVELOPMENT, no a VALIDATION 2024.

## Targets y modelo congelado

V4A usa referencia de entrada `open[t+1]`, horizonte de barras `t+1 ... t+10` inclusivo y escala `ATR[t]`. Las funciones existentes implementan:

- UP_EXCURSION = max(max(high futuro) - entry, 0) / ATR[t].
- DOWN_EXCURSION = max(entry - min(low futuro), 0) / ATR[t].
- MFE_LONG = MAE_SHORT = UP_EXCURSION.
- MFE_SHORT = MAE_LONG = DOWN_EXCURSION.

Se entrenan dos modelos separados, no cuatro redundantes. V4B, V5A y V5B usan un único target `target_directional_bias_10_atr = target_up_excursion_10_atr - target_down_excursion_10_atr`.

En todas las etapas: XGBRegressor; learning_rate=0.01; max_depth=3; n_estimators=200; subsample=0.8; objective=`reg:squarederror`; eval_metric=`rmse`; colsample_bytree=1.0; random_state=42; n_jobs=-1; tree_method=`hist`. No hay búsqueda de hiperparámetros, early stopping adaptativo ni selección entre arquitecturas. V4A registra 14 fits; cada etapa direccional, 7.

Los percentiles de predicción se calculan contra la distribución empírica de predicciones del TRAIN del mismo fit, con `np.searchsorted(..., side="right") / len(train_sorted)`. q90 significa percentil TRAIN >=0.90 y q10 <=0.10; por desplazamiento de distribución y empates, estos subconjuntos no necesariamente contienen el 10% del OOS. La monotonía es Spearman entre índice de bin y media del target real, usando hasta diez bins de percentil TRAIN. No se aplican SL/TP, spread, slippage, comisiones, position sizing ni criterios de rentabilidad en estas etapas diagnósticas.

## V4A: criterios y resultado

Criterios predeclarados por target en README/config: observaciones OOS >=30000; Spearman >=0.10; lift q90 >=1.20; spread q90-q10 >=0.50 ATR; monotonía >=0.70; Spearman positivo en >=5/7 ventanas; q90 por encima de la media en >=5/7 ventanas. Ambos targets pasan todos los criterios.

| Métrica exacta archivada | UP_EXCURSION | DOWN_EXCURSION |
|---|---:|---:|
| rows | 39334 | 39334 |
| mean_excursion_atr | 1.7672791921779107 | 1.791334338575717 |
| median_excursion_atr | 1.29749151736975 | 1.2867745211075015 |
| predicted_mean_atr | 1.8445882055600258 | 1.7500213948625163 |
| spearman | 0.3100280321733645 | 0.3863726286327834 |
| pearson | 0.32595601199973717 | 0.38369831944830185 |
| mae_atr | 1.151128990833224 | 1.1352592993532127 |
| rmse_atr | 1.5903467234115083 | 1.6158967139962594 |
| train_q90_rows | 4475 | 3940 |
| train_q90_mean_atr | 2.706561726062959 | 2.9613806400660323 |
| train_q90_lift | 1.5314850862514378 | 1.6531702520818166 |
| train_q10_rows | 3936 | 4106 |
| train_q10_mean_atr | 0.9763804438659508 | 0.8940560284129069 |
| top_bottom_spread_atr | 1.730181282197008 | 2.0673246116531256 |
| bin_monotonicity | 0.9999999999999999 | 0.9999999999999999 |
| positive_spearman_windows | 7 | 7 |
| top_above_base_windows | 7 | 7 |

Spearman por ventanas, UP: 0.2626459999718069; 0.2867941604534693; 0.337931179114531; 0.3162342672071191; 0.32221724075296354; 0.3099361118954063; 0.36839541064482567.

Spearman por ventanas, DOWN: 0.37281766229844776; 0.4166553171286527; 0.41388554520660464; 0.3572663549400991; 0.35483372649891237; 0.4156803340467867; 0.38167043793114336.

El diagnóstico adicional predicted_UP-predicted_DOWN frente a actual_UP-actual_DOWN tiene Spearman OOS=0.011701432225911001 y Pearson=-0.0038465745129953235. Este bias no era criterio de selección ni filtro en V4A.

## V4B, V5A y V5B: criterios idénticos y rechazo

Los README, configuraciones, frozen JSON y selected JSON coinciden en los ocho filtros: OOS >=30000; Spearman >=0.10; Pearson >=0.10; ventanas con Spearman positivo >=5; q90 bias real >=+0.50 ATR; q10 bias real <=-0.50 ATR; spread q90-q10 >=1.00 ATR; monotonía >=0.70.

Las tres etapas tienen `eligible=false` y exactamente estas razones: `MIN_SPEARMAN`, `MIN_PEARSON`, `MIN_POSITIVE_SPEARMAN_WINDOWS`, `MIN_TOP_DECILE_ACTUAL_BIAS_ATR`, `MAX_BOTTOM_DECILE_ACTUAL_BIAS_ATR`, `MIN_TOP_BOTTOM_SPREAD_ATR`, `MIN_BIN_MONOTONICITY`. Solo pasan mínimo de filas.

| Métrica exacta archivada | V4B | V5A | V5B |
|---|---:|---:|---:|
| mean_actual_bias_atr | -0.024055146397806124 | -0.024055146397806124 | -0.024055146397806117 |
| median_actual_bias_atr | 0.0233486482352969 | 0.0233486482352969 | 0.0233486482352969 |
| mean_predicted_bias_atr | 0.10241812333612307 | 0.11516509257375179 | 0.11656309179961032 |
| spearman | -0.002086540902086007 | 0.004879956952402357 | 0.004513291497576708 |
| pearson | -0.01222795546645942 | -0.0018745476977447657 | -0.001344457286949031 |
| mae_atr | 2.0329150602534636 | 2.0335131731456833 | 2.0335099924989146 |
| rmse_atr | 2.7510161645224462 | 2.7505140945119653 | 2.750625049535516 |
| sign_accuracy | 0.5024930043245993 | 0.503739506486899 | 0.5031544136352073 |
| train_q90_rows | 5000 | 6925 | 6968 |
| train_q90_mean_actual_bias_atr | -0.03108810997523961 | 0.010922929935521302 | -0.0023310171779518194 |
| train_q90_positive_rate | 0.5082 | 0.515667870036101 | 0.5159299655568312 |
| train_q10_rows | 3265 | 3610 | 3598 |
| train_q10_mean_actual_bias_atr | -0.0671750402706329 | 0.1199727904563473 | 0.12420546260842402 |
| train_q10_negative_rate | 0.49678407350689124 | 0.4814404432132964 | 0.4838799332962757 |
| top_bottom_spread_atr | 0.03608693029539328 | -0.109049860520826 | -0.12653647978637583 |
| bin_monotonicity | 0.01818181818181818 | 0.22424242424242422 | 0.2121212121212121 |
| positive_spearman_windows | 4 | 4 | 4 |

V5A incrementa Spearman en 0.006966497854488364 respecto de V4B; V5B lo reduce en 0.0003666654548256489 respecto de V5A. Ninguna diferencia cambia el rechazo predefinido.

## Features y auditorías de preparación

V4A/V4B: 57 features H1 de vela, momentum, indicadores normalizados, distancias/rangos, breakouts, tiempo/sesión y régimen. Listas completas en `config_v4a.py` y `config_v4b.py`.

V5A: conserva 57 H1 y agrega 16 H4, 18 D1 y 17 de estructura diaria/semanal/sesiones, total=108. H1 con timestamp t se evalúa al cierre t+1h. H4/D1 se une mediante `merge_asof` backward, permitiendo coincidencia exacta con `available_time` de barras cerradas. H4 requiere 4 H1 contiguas; D1 requiere al menos 18 H1 y solo se habilita al comienzo del día siguiente. Sesiones UTC: Asia 23:00-07:59; Londres 08:00-15:59; Nueva York 13:00-20:59. Extremos de sesión usan información observada hasta la H1 actual y, fuera de sesión, se conserva la última sesión conocida.

`dataset_v5a_audit.json` registra 65877 filas, 223 columnas, identidad del target sin error, cero NaN/Inf en features, cero nuevas features constantes, 15910 H4 completas, 2746 D1 completas, máximo lookahead H4=0 segundos y D1=0 segundos. Primeras disponibilidades H4=`2016-01-26 08:00 UTC`, D1=`2016-01-27 00:00 UTC`.

V5B: conserva 108 features V5A y agrega 50 M1 de trayectoria intrahora, momentum de 5/15/30 minutos, eficiencia/reversals, volatilidad, timing del high/low, volumen de ticks y presiones/rechazo ponderados. Regla causal: solo M1 de `[timestamp_H1[t], timestamp_H1[t]+1h)`; no M1 de t+1. El preparador procesa bloques de 250000 filas. Permite horas parciales y NaN M1 cuando falte información; XGBoost los maneja. Los filtros de preparación exigen cobertura M1 DEVELOPMENT >=98%, ausencia de lookahead, y >=95% de H1 auditadas con OHLC M1 reconstruido dentro de 1 pip.

`dataset_v5b_audit.json` registra:

- Fuente `C:\cTraderLogs\v5B\EURUSD_M1_2016_2023.csv`, 2965722 filas válidas/filtradas, cero duplicados removidos, desde `2016-01-03 22:05 UTC` hasta `2023-12-29 21:24 UTC`.
- 49791 horas micro reconstruidas; match=49404/49404 H1 DEVELOPMENT, tasa=1.0.
- Conteo M1 por H1: media=59.562849162011176, std=1.892608183948868, mínimo=3, p1=51, p10=59, mediana=60, máximo=60. H1 con >=55 M1: 48311; con exactamente 60 M1: 43320.
- Máximo lookahead=-60 segundos. H1 OHLC auditadas=49256; tasa dentro de 1 pip=1.0; mediana y p99 de diferencia OHLC máxima=0 pips.
- Error máximo identidad bias=3.552713678800501e-15, compatible con redondeo flotante.
- Algunas features tienen ausencias mínimas; el diseño las admite. La mayoría tienen missing rate=0 sobre DEVELOPMENT con match.
- Las filas 2024-2026 del dataset final no tienen microfeatures M1 por diseño y no se ejecutan.

La importancia promedio por grupos V5B (`feature_group_importance_v5b.csv`, ALL_MEAN) es H1=0.32897841016425183; D1=0.24401465909821646; sesiones=0.18495267383488162; H4=0.1513208524390523; M1=0.09073341418323773. Es un diagnóstico del modelo ajustado; no convierte un target OOS rechazado en señal validada.

## Fuentes y cronología archivada

| Etapa | run_id | Inicio UTC | Fin UTC | Carpeta |
|---|---|---|---|---|
| V4A | bcd06e61-09ad-47b7-a6d0-9aebc90949f5 | 2026-09-03T21:14:02.750648+00:00 | 2026-09-03T21:14:10.592678+00:00 | `C:\cTraderLogs\v4A\results_v4a_diagnostics\diag_v4a_20260903_211402_bcd06e61` |
| V4B | 1df98b6a-6c53-47b5-962f-12f3a47ff44f | 2026-09-03T23:43:57.972207+00:00 | 2026-09-03T23:44:01.652756+00:00 | `C:\cTraderLogs\v4B\results_v4b_diagnostics\diag_v4b_20260903_234357_1df98b6a` |
| V5A | 15dc2c2e-fd81-462d-bb30-bee9be9327ff | 2026-09-12T16:48:50.205773+00:00 | 2026-09-12T16:48:55.930174+00:00 | `C:\cTraderLogs\v5A\results_v5a_diagnostics\diag_v5a_20260912_164850_15dc2c2e` |
| V5B | bbad622f-7390-43e7-ac9c-4fea740d4ea4 | 2026-09-12T17:49:27.530167+00:00 | 2026-09-12T17:49:36.946321+00:00 | `C:\cTraderLogs\v5B\results_v5b_diagnostics\diag_v5b_20260912_174927_bbad622f` |

En cada carpeta de resultados se leyeron `selected_*.json`, `execution_metadata_*.json`, `analysis_system_*.log`, `walk_forward_diagnostics_*.csv` y `oos_predictions_*.csv`. Se cotejaron con los respectivos `README_V*.txt`, `config_*.py`, `run_diagnostics_*.py` y `frozen*.json` de su etapa. Para causalidad/targets se revisaron además `trading_logic_v4a.py`, `trading_logic_v4b.py`, `feature_engineering_v5a.py` y los `dataset_*_audit.json`. V4A incluye `directional_bias_diagnostics_v4a.csv`; V5B incluye el diagnóstico por grupo de features.

Los JSON congelados son `C:\cTraderLogs\v4A\frozen_excursion_models.json`, `C:\cTraderLogs\v4B\frozen_directional_model.json`, `C:\cTraderLogs\v5A\frozen_directional_model_v5a.json` y `C:\cTraderLogs\v5B\frozen_directional_model_v5b.json`.

## Limitaciones de procedencia

1. Los frozen JSON contienen especificaciones de arquitectura/protocolo, no pesos de modelos entrenados. Los selected JSON contienen métricas y parámetros; las predicciones OOS sí están archivadas.
2. Los scripts históricos no leen ni comparan los frozen JSON durante la ejecución. README/config/frozen/logs/resultados presentes son coherentes, pero esto no demuestra un sello inmutable anterior a observar los resultados.
3. Los metadatos históricos no registran hashes de datasets/scripts ni versiones de Python/pandas/XGBoost. Esta auditoría reconstruye el estado disponible y no atribuye procedencia criptográfica retrospectiva.
4. Los contadores Validation/Test se escriben como constantes declarativas. La selección DEVELOPMENT del código y los rangos de los CSV ofrecen evidencia adicional de que estas corridas archivadas no evaluaron 2024-2026.
5. Las métricas reportadas son las exactas almacenadas, cotejadas entre resultados/logs y rangos CSV; no se reentrenaron las etapas históricas para reproducirlas.
6. Este informe no audita V1-V3 ni afirma ausencia de otras ejecuciones fuera del alcance revisado.

## Contexto V6A y decisión metodológica vigente

V6A reutiliza predicciones OOS congeladas V4A para seleccionar alta expansión y deja que un breakout posterior determine dirección. El resultado de la primera corrida, cero confirmaciones por comparación M1/H1 con distintas resoluciones temporales pandas, es técnicamente inválido y no constituye rechazo económico de la hipótesis. Corregir unidades temporales a `datetime64[ns]` es una reparación de implementación, no permiso para alterar thresholds o elegir criterios después del resultado.

Actualización comunicada por el agente principal de esta auditoría: la corrida corregida con identificador corto `a7d65462` produjo `eligible=false`, por criterios de edge, dominancia y ventanas. Su configuración, timestamp fix, integridad y resultados detallados se documentan por separado por el agente principal; no fueron ejecutados ni reanalizados por esta subtarea histórica.

La decisión vigente es mantener los resultados históricos y criterios originales, conservar la corrida inicial inválida identificada como tal, reportar la ejecución corregida y no ejecutar VALIDATION 2024 ni TEST 2025-2026 sin autorización explícita del usuario. Este informe no propone ni ejecuta otra versión.
