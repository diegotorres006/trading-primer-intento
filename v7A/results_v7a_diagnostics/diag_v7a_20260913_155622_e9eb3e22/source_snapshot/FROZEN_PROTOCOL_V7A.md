# V7A — BREAKOUT QUALITY / CONTINUATION DIAGNOSTICS

**Estado: PROPUESTA CONGELADA PARA REVISIÓN DEL USUARIO. EJECUCIÓN NO AUTORIZADA.**

Revisión: V7A-PROPOSAL-02. Fecha: 2026-09-13. Aprobación conceptual recibida; ejecución todavía no autorizada. Esta revisión incorpora únicamente los tres cambios solicitados: gate adicional de consistencia high-expansion, linaje V4A inequívocamente limitado al archivo OOS existente y macro-promedios anuales descriptivos. Este archivo, la configuración y sus hashes se guardan antes de construir el dataset de features, entrenar o evaluar V7A. No se han observado resultados V7A. El usuario debe revisar los criterios y autorizar explícitamente la ejecución. Cualquier cambio solicitado antes de ejecutar se documentará como otra revisión, preservando esta propuesta y su hash. Después de observar resultados no se modificará ningún criterio de esta revisión.

## 1. Antecedente cerrado e hipótesis nueva

V6A está oficialmente RECHAZADA para V6B económico. Hallazgos oficiales: 5.875 confirmadas de alta expansión; edge −0,07049 ATR; dominancia 48,70%; ventanas positivas 3/7; lift MFE 1,5607×. No se modifican sus thresholds, motor ni resultados. V4A identifica expansión, pero el primer breakout H1 no aportó la dirección explotable exigida.

V7A pregunta si, **después de observar ese breakout**, la geometría y el recorrido ya disponibles permiten ordenar su edge futuro. Es regresión de calidad/continuación condicionada a una dirección observada; no clasificación LONG/SHORT, no inversión de dirección, no segundo breakout ni redefinición de entrada.

La evidencia V7A será DEVELOPMENT. La reutilización de este período y de modelos elegidos durante el desarrollo no constituye validación independiente. Aprobar V7A solo justificaría considerar una siguiente etapa mediante un nuevo protocolo; no autoriza backtest económico, VALIDATION o TEST.

## 2. Fuentes, universo y elegibilidad

Fuentes permitidas:

- `C:\cTraderLogs\v6A\results_v6a_diagnostics\diag_v6a_20260913_061332_a7d65462\breakout_events_v6a.csv` y sus summary/metadata para linaje.
- `C:\cTraderLogs\v6A\EURUSD_M1_2016_2023.csv`, columnas TimestampUTC/Open/High/Low/Close/TickVolume.
- Predicciones y percentiles OOS V4A ya archivados en `C:\cTraderLogs\v4A\results_v4a_diagnostics\diag_v4a_20260903_211402_bcd06e61\oos_predictions_v4a.csv`, junto con especificaciones y metadatos archivados para auditar su linaje; sin reentrenar, refitear, recalibrar o regenerar modelos/predicciones V4A.

No se necesita cargar el dataset H1 mixto de 2016–2026 para construir V7A. Los eventos ya contienen ATR, niveles, scores y percentiles necesarios. Todos los tiempos se normalizan a `datetime64[ns, UTC]`.

**Población primaria:** todos los eventos `breakout_status == CONFIRMED` de la corrida corregida V6A, LONG y SHORT juntos. Son 36.432 eventos fuente antes de las nuevas restricciones temporales. No se limita el entrenamiento a las 5.875 confirmaciones de alta expansión.

Elegibilidad causal, previa a targets y scores V7A:

1. Señal, confirmación, entrada y horizonte nominal pertenecen a DEVELOPMENT; ninguna fecha alcanza 2024.
2. `entry_time_utc == breakout_time_utc + 1 minuto`. V6A admitía el siguiente M1 disponible, que a veces salta minutos; V7A excluye esos casos para cumplir literalmente el instante solicitado. No desplaza entradas ni recalcula sus targets. Registrar el número excluido sin utilizar su edge para decidir.
3. El Open de esa M1 debe coincidir con `entry_price` V6A, tolerancia absoluta 1e-10 de precio; ATR positivo y datos esenciales finitos; OHLC de confirmación válido, timestamp único. Una inconsistencia aborta la corrida: no se depura por resultado.
4. Reglas de purga y pertenencia a ventanas de la sección 6.

Cada evento se identifica por timestamp H1 + confirmación + entrada; no agrupar, desduplicar señales distintas, equilibrar direcciones ni submuestrear según target. El solapamiento entre eventos permanece documentado.

**Subgrupo congelado con gate adicional de consistencia G8:** alta expansión V4A `max(train_percentile_up, train_percentile_down) >= 0.90`, idéntica a la selección high-expansion V6A. TRAIN y evaluación primaria siguen usando todos los breakouts confirmados elegibles. Dentro de este subgrupo se aplica la misma selección V7A q90, calculada respecto al TRAIN completo de su fold: no se reentrena ni se recalculan percentiles de calidad dentro del subgrupo. Para aprobar, su mean target q90 debe ser >0 y su uplift frente al baseline high-expansion debe ser >0 simultáneamente en al menos 4/5 años. No se añaden mínimos de magnitud, dominancia ni tamaño de muestra al subgrupo. G8 es obligatorio además de G1–G7; un buen resultado del subgrupo no rescata un fallo primario.

## 3. Target y horizonte

`target_post_breakout_edge_atr = post_breakout_MFE_ATR - post_breakout_MAE_ATR`.

Mapeo exacto: copiar `post_edge_atr` del evento V6A y verificar su igualdad con `post_mfe_atr - post_mae_atr` mediante atol=1e-10, rtol=1e-10. No se redefine ni recorta el target, ni se winsoriza, binariza, log-transforma o normaliza usando su distribución.

Sean `t` la apertura de la H1 señal, `b` la apertura de la M1 que confirma y `e=b+1min` la entrada. El horizonte nominal termina en **h = t + 1h + 600min**, no en e+600min. Se conservan el precio de entrada, ATR de H1 señal y política de horizonte parcial de V6A. El label abarca las M1 disponibles con apertura en [e,h). No se usan datos de 2024 para completar horizontes.

Los targets de TRAIN solo son utilizables cuando su horizonte nominal ya terminó. La dominancia descriptiva es `target > 0`; target=0 cuenta como no favorable. MFE−MAE no es P&L ni retorno de una salida ejecutable.

## 4. Instante de información, signos y 21 features

La predicción se emite al conocer **únicamente el Open de e**. Se permite OHLC/TickVolume completos de b y anteriores. Se prohíben High, Low, Close y TickVolume de e, y cualquier M1 posterior. También se prohíbe obtener disponibilidad de features a partir de una búsqueda hacia adelante.

Notación: d=+1 para LONG y −1 para SHORT; A=atr_14 de H1 señal; L=signal_high para LONG y signal_low para SHORT; F=High_b para LONG y Low_b para SHORT. Positivo en una variable de movimiento significa favorable al breakout en ambas direcciones. Las magnitudes neutrales de expansión/actividad/rango/cobertura no representan dirección.

`Wk = {b−(k−1)min, ..., b}`, k aperturas M1 exactas de reloj. `P25 = {b−29min, ..., b−5min}` son los 25 minutos anteriores a W5: no se solapan. ΔC_i=C_i−C_(i−1min). Para momentum/eficiencia hace falta también el close en el minuto inmediatamente anterior a la ventana. No se sustituyen minutos por los últimos k registros disponibles.

| # | Feature | Fórmula y significado |
|---|---|---|
| 1 | v4a_predicted_total_atr | predicted_up_atr + predicted_down_atr; magnitud congelada |
| 2 | v4a_expansion_percentile | max(train_percentile_up, train_percentile_down); magnitud relativa a TRAIN V4A |
| 3 | v4a_predicted_bias_aligned_atr | d × (predicted_up_atr − predicted_down_atr); contraste favorable/adverso ya congelado |
| 4 | v4a_percentile_bias_aligned | d × (train_percentile_up − train_percentile_down) |
| 5 | breakout_delay_fraction | (b − (t+1h)) en minutos / 120; retraso observado |
| 6 | breakout_overshoot_atr | d × (F − L) / A; extremo alcanzado más allá del nivel |
| 7 | signal_h1_range_atr | (signal_high − signal_low) / A |
| 8 | momentum_5m_aligned_atr | d × (Close_b − Close_(b−5min)) / A |
| 9 | momentum_15m_aligned_atr | d × (Close_b − Close_(b−15min)) / A |
| 10 | momentum_30m_aligned_atr | d × (Close_b − Close_(b−30min)) / A |
| 11 | path_efficiency_30m_aligned | d × (Close_b − Close_(b−30min)) / Σ_W30 abs(ΔC_i); rango [−1,+1] |
| 12 | tick_volume_imbalance_15m_aligned | Σ_W15[d × sign(Close_i−Open_i) × TickVolume_i] / Σ_W15 TickVolume_i; doji=0 |
| 13 | tick_volume_acceleration_5_vs_25 | ln((mean_W5 TickVolume + 1)/(mean_P25 TickVolume + 1)); actividad reciente frente a previa |
| 14 | range_acceleration_5_vs_25 | (mean_W5 R − mean_P25 R)/(mean_W5 R + mean_P25 R), R=(High−Low)/A; proxy de aceleración de volatilidad, [−1,+1] |
| 15 | breakout_body_aligned_atr | d × (Close_b − Open_b) / A |
| 16 | breakout_close_location_aligned | d × [2(Close_b−Low_b)/(High_b−Low_b)−1] |
| 17 | rejection_from_favorable_extreme_atr | −d × (F − Close_b) / A; retroceso desde el extremo favorable, siempre <=0; incluye mecha/rechazo, no otra variable duplicada de wick |
| 18 | breakout_close_beyond_level_atr | d × (Close_b − L) / A; retención o rechazo del nivel al cierre |
| 19 | entry_open_beyond_level_atr | d × (Open_e − L) / A; posición real al entrar |
| 20 | entry_gap_aligned_atr | d × (Open_e − Close_b) / A; cambio de precio ya conocido al Open |
| 21 | history_coverage_30m | número de timestamps M1 observados en W30 / 30; cobertura exclusivamente pasada |

TickVolume es un **proxy de actividad por ticks**, no volumen negociado ni flujo comprador/vendedor real. La regla con el signo del cuerpo es una aproximación declarada, no una identificación de agresores.

Política fija de faltantes y denominadores:

- Momentum k y eficiencia requieren todos los minutos de su ventana y su close anterior; si falta alguno, feature=NaN. Imbalance requiere W15 completo; aceleraciones requieren W30 completo; si faltan minutos, NaN. Coverage cuenta lo observado, sin imputar precios.
- Con historia completa, denominador cero en eficiencia, imbalance o aceleración de rango produce 0; rango b cero produce close_location=0. No usar epsilons ajustables ni winsorizar extremos. El +1 de volumen es fijo y solo evita log(0).
- TickVolume faltante, no finito o negativo invalida las features de volumen que lo usan (NaN) y se audita. OHLC esenciales inválidos, duplicados o desalineados son error de integridad y abortan; no se eliminan filas a conveniencia.
- XGB maneja NaN de forma nativa. No eliminar eventos por faltantes de features históricas, imputar con futuro, elegir features por importancia ni cambiar la política tras ver rendimiento.

Lista cerrada: no se reutilizan las 158 features V5B. No entran como X: dirección cruda, timestamps/año, window/run_id/IDs, etiquetas V4A realizadas, `realized_original_bias_atr`, cualquier `post_*`, `dominance_correct`, `final_return_atr`, `first_1atr_outcome` o cobertura futura. `post_minutes_available` es duración nominal V6A y tampoco se usa.

Separación de implementación exigida tras autorización: `build_features(past_m1_through_b, entry_open_only, frozen_context)` no recibe targets ni OHLCV completos de e. Los labels se unen después por event_id con validación uno-a-uno. Prueba causal obligatoria con series sintéticas: alterar OHLCV de e salvo Open y cualquier barra posterior no puede alterar ninguna X; tampoco los gaps futuros. Una reflexión de precios y LONG↔SHORT conserva las features alineadas al intercambiar los scores UP/DOWN.

## 5. Modelo único

Un solo tipo de modelo y configuración, `XGBRegressor`. Un ajuste nuevo por cada una de las cinco ventanas; **5 fits totales**, ningún ensemble, modelo por dirección, stacking adicional o refit final sobre todo DEVELOPMENT.

Parámetros: objective=`reg:squarederror`, eval_metric=`rmse`, n_estimators=200, learning_rate=0.01, max_depth=3, subsample=0.8, colsample_bytree=1.0, min_child_weight=1.0, gamma=0, reg_alpha=0, reg_lambda=1, max_delta_step=0, max_bin=256, base_score=0.0, tree_method=`hist`, device=`cpu`, random_state=42, n_jobs=1, missing=NaN. sample_weight ausente: igual peso por evento. Se fijan estos valores por simplicidad y continuidad con la arquitectura anterior; no por resultados V7A.

No búsqueda, early stopping, eval_set OOS durante fit, escalado, selección de features, balanceo, calibración de predicciones ni optimización de semilla. El número de árboles permanece 200. Versión propuesta de entorno encontrada sin entrenar: Python 3.11.9; XGBoost 3.2.0; pandas 3.0.5; numpy 2.4.6; scipy 1.17.1; scikit-learn 1.9.0. Si el entorno cambia, registrar y resolver compatibilidad antes de ejecutar; no comparar versiones por rendimiento.

## 6. Walk-Forward nuevo y purga

La asignación se hace por **entry_time_utc**, nunca por window V4A/V6A. Orden estable por entrada, confirmación, señal. TRAIN expanding desde el primer evento elegible de 2017; 2017–2018 sirven de arranque y no aportan evaluación OOS V7A.

| WF nuevo | TRAIN por entry_time UTC | OOS DEVELOPMENT por entry_time UTC |
|---|---|---|
| 0 | primer evento elegible de 2017 hasta <2019-01-01 | [2019-01-01, 2020-01-01) |
| 1 | primer evento elegible de 2017 hasta <2020-01-01 | [2020-01-01, 2021-01-01) |
| 2 | primer evento elegible de 2017 hasta <2021-01-01 | [2021-01-01, 2022-01-01) |
| 3 | primer evento elegible de 2017 hasta <2022-01-01 | [2022-01-01, 2023-01-01) |
| 4 | primer evento elegible de 2017 hasta <2023-01-01 | [2023-01-01, 2024-01-01) |

Todas las fronteras son 00:00:00 UTC. Para un año con inicio S y fin exclusivo E:

- TRAIN: entry<S **y horizon_end<=S**. Esto purga cualquier label aún no disponible al origen del fit.
- OOS: S<=entry<E **y horizon_end<=E**, con guardia global estricta horizon_end<2024-01-01. No se puntúan outcomes que invadan el siguiente bloque anual.
- No entrenar con eventos futuros, shuffle, k-fold aleatorio ni holdout de 2024. Los eventos OOS de años previos pueden incorporarse al TRAIN de años posteriores cuando sus labels estén disponibles.
- No se añade embargo arbitrario: la purga por intervalos reales [entry,horizon_end) evita solapamiento de targets a través de la frontera. Historia de features anterior a S es lícita y disponible; solapamiento dentro de TRAIN u OOS se informa.
- Mínimos operativos previos a fit: >=3.000 eventos TRAIN y >=2.000 OOS en cada año, después de elegibilidad/purga. Si no hay cinco ventanas factibles, declarar INSUFFICIENT_DATA y detener, sin acortar años ni reducir mínimos.

Linaje V4A: **V7A solo puede consumir las predicciones y percentiles OOS V4A ya archivados para cada evento. Está prohibido reentrenar, refitear, recalibrar o regenerar modelos/predicciones V4A durante V7A.** Los valores UP/DOWN y sus percentiles se leen de los eventos V6A y se contrastan con el archivo OOS V4A de origen mediante timestamp de señal, target y fold. No se ejecuta ningún modelo V4A ni se vuelve a calcular ningún percentil V4A.

Registrar por evento `v4a_source_run_id`, `v4a_source_fold` y SHA256 del archivo OOS V4A de origen. `v4a_source_fold` corresponde al campo `window` original V4A conservado en V6A; comprobar que UP y DOWN provienen del mismo fold del archivo fuente. El fold V7A se registra por separado. Estos identificadores son metadatos de auditoría, nunca features.

Que distintos eventos procedan de distintos folds históricos V4A no implica actualización de modelos durante V7A: todos sus scores ya existen y permanecen inmutables. Auditar mediante los registros históricos la disponibilidad del último label TRAIN de cada fold de origen usando el cierre de la última barra H1 consumida por ese label, no un desplazamiento de diez horas. Debe preceder o igualar el cierre de la señal y la entrada V7A. Si no se puede acreditar el linaje o hay discrepancias con el archivo OOS, abortar sin reconstruir predicciones. No se reutilizan los folds V4A como evaluación V7A. Los labels realizados V4A no entran en X.

## 7. Selección de calidad congelada y métricas

Una sola selección primaria: **percentil TRAIN del score V7A >=0,90**. Es distinta del percentil de expansión V4A.

En cada fit, predecir X_TRAIN con ese mismo modelo de 200 árboles; sea T la lista de predicciones TRAIN ordenada. Para cualquier score z: `quality_train_percentile(z) = searchsorted(T, z, side='right') / len(T)`. Se incluyen empates por la derecha. Seleccionado q90 si percentil>=0,90. No calcular cuantiles sobre OOS, no forzar que 10% OOS sea seleccionado, no probar q80/q95/pred>0 y no usar el subgrupo de mejor resultado. Esta calibración usa predicciones in-sample TRAIN; se declara su posible desplazamiento fuera de muestra, sin corregirlo a posteriori.

La selección se congela para el año completo. Para gráficos descriptivos, bottom q10 significa percentil<=0,10. Diez bins: [0,0.1), [0.1,0.2), ..., [0.9,1], incluyendo 1 en el último. Las cohortes q10 y q90 siguen sus desigualdades exactas aunque sus empates no coincidan con esos bins.

Métricas primarias, por año y agrupadas usando todos los eventos OOS elegibles con igual peso:

- Spearman(score V7A, target); empates con rangos promedio; score o target constante -> correlación no definida, no pasa.
- N OOS, N q90, tasa de selección, mean/median target q90, dominance q90=P(target>0).
- Baseline: todos los eventos OOS elegibles del mismo año; pooled baseline=todos los OOS elegibles de los cinco años. Uplift absoluto=mean(target q90)−mean(target baseline), en ATR. No ratio de edge con baseline cercano a cero/negativo.
- Estabilidad: años con Spearman>0; años en que mean(target q90)>0 **y** uplift q90>0 simultáneamente.

Consistencia high-expansion G8: para cada año y, sea H_y el conjunto de todos los OOS elegibles de alta expansión V4A y QH_y su intersección con la selección de calidad V7A q90. `edge_q90_high_expansion_y = mean(target en QH_y)` y `uplift_high_expansion_y = mean(target en QH_y) − mean(target en H_y)`. El baseline incluye a todos los high-expansion elegibles del año, no solo los no seleccionados. El año cuenta para G8 únicamente si ambas métricas son finitas y estrictamente >0. Un año sin baseline o sin selección q90 en el subgrupo no cuenta como positivo; el denominador permanece en cinco años, sin añadir otro umbral de muestra.

**Macro-promedios descriptivos adicionales de la población primaria:** `macro_mean_edge_q90_atr = (1/5) × Σ_y mean(target q90 del año y)` y `macro_uplift_q90_atr = (1/5) × Σ_y [mean(target q90 del año y) − mean(target baseline del año y)]`, para y=2019,2020,2021,2022,2023. Cada año pesa exactamente 1/5, independientemente del número de eventos. Se reportan junto a los agregados pooled existentes; no los sustituyen ni constituyen un criterio adicional de aprobación. Si alguna de las cinco medias necesarias no está definida, el macro-promedio correspondiente se registra como no definido; no se omiten años ni se redistribuyen sus pesos.

Descriptivas sin poder de aprobación alternativo: Pearson, MAE/RMSE/R², MAE/RMSE de predictor constante igual a media y_TRAIN de su fold, media/mediana/p10/p90 del target, mean MFE y MAE q90, retorno final V6A y primer paso +/-1ATR, q10 y spread q90−q10, deciles/monotonía, importancia gain por feature/fold, resultados LONG/SHORT y macro-promedios indicados. Las métricas restantes del subgrupo high-expansion son descriptivas salvo la consistencia expresamente exigida por G8. Ninguna descriptiva cambia la selección, el modelo o el dictamen. No se realizan tests iid ni se presentan los eventos solapados como trades independientes.

## 8. Criterios de aprobación propuestos — todos obligatorios

| ID | Criterio primario predeclarado | Mínimo |
|---|---|---|
| G1 | Muestra OOS y selección de calidad | N OOS>=20.000; N q90>=1.000; N q90>=100 en cada uno de los cinco años |
| G2 | Correlación de calidad OOS agrupada | Spearman>=0,10 |
| G3 | Edge medio de calidad q90 OOS | >=+0,20 ATR |
| G4 | Dominancia de calidad q90 OOS | >=55% |
| G5 | Mejora absoluta q90 frente a todos los elegibles OOS | >=+0,20 ATR |
| G6 | Estabilidad de ordenación | Spearman>0 en >=4/5 años |
| G7 | Estabilidad de continuación e incremento | mean target q90>0 y uplift q90>0 simultáneamente en >=4/5 años |
| G8 | Consistencia en el subgrupo congelado V4A high-expansion >=q90 | mean target de la selección V7A q90>0 y uplift vs baseline high-expansion>0 simultáneamente en >=4/5 años; sin otros mínimos de magnitud, dominancia o muestra del subgrupo |

Justificación ex ante: G1 evita aprobar una cola mínima; G2/G6 requieren capacidad de ordenar y persistencia; G3/G4 requieren calidad favorable; G5 exige valor incremental sobre la población de breakouts, no solo una media de mercado; G7 impide que un solo año domine la conclusión. Los tamaños y valores son decisiones metodológicas propuestas ahora, sin evaluar V7A. Los 0,20 ATR y 55% preservan exigencia de calidad semejante a la etapa anterior, no son estimaciones de rentabilidad neta.

G1–G7 permanecen sin cambios. G8 añade exclusivamente la consistencia solicitada dentro de high-expansion, sin modificar la población de TRAIN, la evaluación primaria, el modelo ni el q90 de calidad. Los macro-promedios son descriptivos y no añaden gates.

Evaluación con precisión completa, no cifras redondeadas. Cinco ventanas obligatorias. Una métrica requerida no finita, muestra insuficiente o fallo de auditoría nunca aprueba. Para el conteo anual de G8 se aplica exactamente la regla de finitud y años positivos de la sección 7. Estados: APPROVED_DIAGNOSTIC si pasan todas las auditorías y G1–G8; REJECTED si una métrica válida falla; INSUFFICIENT_DATA si faltan ventanas/muestra; INVALID_RUN si falla integridad o causalidad. Ninguno habilita automáticamente otra etapa.

## 9. Registro y controles de ejecución futura

Estado actual: cero construcciones de dataset/features V7A, cero fits, cero diagnósticos V7A, cero ejecuciones VALIDATION/TEST. No hay runner habilitado en esta entrega. Solo se diseñó el protocolo, configuración y esquema de features, y se registraron hashes/documentos. La autorización del usuario es una condición pendiente, no inferible del nombre FROZEN_PROTOCOL.

Antes del primer fit, tras autorización:

1. Registrar autorización y SHA256 de la revisión aprobada; comprobar igualdad protocolo/config/features y hashes fuente. Guardar snapshot inmutable de código/config/protocolo, versión de librerías, seed, comando y timestamps UTC en carpeta nueva con UUID.
2. Ejecutar únicamente auditoría causal y preparación DEVELOPMENT: linaje V4A, identidad de target V6A, columnas permitidas, entrada exacta, nanosegundos, cobertura pasada y rangos/purgas. Probar invariancia a mutaciones del futuro e inversión LONG/SHORT con datos sintéticos. Registrar todos los descartes por reglas previas, sin examinar rendimiento para cambiarlas.
3. Construir una sola matriz con las 21 features; guardar SHA256, NaN por feature, timestamps máximos de fuente por evento y split manifest con pertenencia TRAIN/OOS y horizon_end. Abort si alguna X usa información posterior al instante permitido.
4. Correr exactamente cinco fits V7A con la configuración aprobada; guardar cada modelo, predicciones TRAIN necesarias para reproducir ECDF y predicciones OOS con score/percentil/cohorte/event_id/target y metadatos `v4a_source_run_id`, `v4a_source_fold`, SHA256 del OOS V4A y fold V7A separado. Cero fits, refits, recalibraciones o regeneraciones V4A. Nunca sobrescribir un run; guardar hashes fuente antes y después.
5. Exportar `oos_predictions_v7a.csv`, `walk_forward_diagnostics_v7a.csv`, `quality_selection_diagnostics_v7a.csv`, `train_percentile_bins_v7a.csv`, `feature_importance_v7a.csv`, `data_audit_v7a.json`, `split_manifest_v7a.csv`, `summary_v7a.json`, `execution_metadata_v7a.json`, `analysis_system_v7a.log`, `manifest_sha256.json` y modelos por fold. Los archivos de preparación pertenecen al mismo run.
6. Recalcular G1–G8 automáticamente desde OOS y contrastar todos los agregados pooled y macro-promedios descriptivos. Guardar por año las métricas y el booleano de consistencia high-expansion de G8. Registrar dictamen y razón de cada filtro. La ejecución fallida o abortada también conserva carpeta, logs, configuración, error y hashes; nunca se elimina del historial.

No realizar búsquedas posteriores, modificar cohorts ni thresholds, borrar corridas negativas, iniciar una versión económica o tocar VALIDATION 2024 / TEST 2025–2026 sin una nueva instrucción explícita del usuario.
