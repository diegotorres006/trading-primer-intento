# Informe final V7A-PROPOSAL-02

**Dictamen: REJECTED. Pasan G1 y G6; fallan G2, G3, G4, G5, G7 y G8.**

La regresión de calidad no identifica continuación favorable bajo el protocolo congelado: Spearman pooled cercano a cero y edge q90 inferior al baseline. El resultado permanece negativo sin cambios posteriores de selección, features, modelo o gates.

## Ejecución y auditorías

Run ID: `e9eb3e22-a6a3-48b3-a496-0a0698c40a72`. Corrida preparada/autorizada el 13-sep-2026 y ejecutada el 14-sep-2026; se retomaron los archivos completos existentes después del rate limit, sin reiniciar el diseño.

Protocolo oficial SHA256: `978c5a4115f13437ae9d20f2cb80fc6e46adb000566358d49c21981e0f3d584f`.

- Auditorías completas PASS antes del primer fit, incluidas 11 pruebas sintéticas de fórmulas, invariancia futura, reflexión LONG/SHORT, faltantes de minutos y límites de acceso.
- 36.432 confirmaciones fuente; 162 excluidas únicamente por la regla de entry distinta de breakout+1 minuto; 36.270 elegibles.
- Las 21 features conservaron NaN históricos según el protocolo; no se eliminaron filas por sus valores o outcomes.
- Exactamente 5 fits XGBRegressor, 200 árboles por fit, parámetros idénticos en las cinco ventanas, sin búsqueda, early stopping o refit final.
- Linaje de scores y percentiles archivados V4A acreditado por evento/fold y por cierre real del último label TRAIN. Cero ejecuciones V4A.
- G1–G8 y macro-promedios recalculados desde OOS guardado y comprobados independientemente. ECDF reconstruida desde los cinco CSV TRAIN, sin usar percentiles OOS.
- VALIDATION 2024, TEST 2025–2026 y V7B: cero ejecuciones.

## Gates oficiales

| Gate | Exigido | Observado | Resultado |
|---|---|---|---|
| G1 | OOS>=20.000; q90>=1.000; q90>=100/año | 28.624 OOS; 2.625 q90; mínimo anual 442 | PASA |
| G2 | Spearman pooled>=0,10 | 0.005077 | FALLA |
| G3 | Edge q90>=+0,20 ATR | -0.067106 ATR | FALLA |
| G4 | Dominancia q90>=55% | 48.3810% | FALLA |
| G5 | Uplift q90>=+0,20 ATR | -0.017255 ATR | FALLA |
| G6 | Spearman positivo>=4/5 años | 4/5: 2019, 2020, 2021, 2022 | PASA |
| G7 | Edge q90>0 y uplift>0 simultáneamente>=4/5 años | 1/5: 2023 | FALLA |
| G8 | Ambas condiciones positivas en high-expansion>=4/5 años | 1/5: 2021 | FALLA |

## Métricas pooled

Todos los edges, errores y uplifts están expresados en ATR; uplift es diferencia absoluta respecto al baseline del mismo universo.

| Métrica | Primario | V4A high-expansion |
|---|---:|---:|
| Eventos OOS | 28624 | 4784 |
| Seleccionados V7A q90 | 2625 | 604 |
| Tasa de selección | 9.1706% | 12.6254% |
| Spearman | 0.005077 | 0.002495 |
| Pearson | 0.001315 | -0.004393 |
| Edge baseline | -0.049851 | -0.055885 |
| Edge q90 | -0.067106 | -0.061432 |
| Mediana edge q90 | -0.092846 | -0.273804 |
| Dominancia q90 | 48.3810% | 47.1854% |
| Uplift q90 | -0.017255 | -0.005548 |
| MAE modelo | 1.998592 | 3.144734 |
| RMSE modelo | 2.742937 | 4.019017 |
| R² | -0.001861 | -0.004633 |
| MAE baseline media TRAIN | 1.996953 | 3.137365 |
| RMSE baseline media TRAIN | 2.740551 | 4.010191 |

## Cada año: población primaria

| Año | N OOS | N q90 | Spearman | Edge baseline | Edge q90 | Uplift | Dominancia q90 | Edge y uplift >0 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2019 | 5710 | 648 | 0.013715 | -0.101817 | -0.137727 | -0.035910 | 47.3765% | No |
| 2020 | 5757 | 457 | 0.001837 | -0.035531 | -0.050295 | -0.014764 | 48.3589% | No |
| 2021 | 5780 | 442 | 0.025497 | -0.078699 | -0.115739 | -0.037040 | 49.5475% | No |
| 2022 | 5685 | 519 | 0.004342 | -0.009486 | -0.097067 | -0.087581 | 45.8574% | No |
| 2023 | 5692 | 559 | -0.011244 | -0.023224 | 0.067287 | 0.090511 | 50.9839% | Sí |

## Cada año: subgrupo V4A high-expansion

| Año | N OOS | N q90 | Spearman | Edge baseline | Edge q90 | Uplift | Dominancia q90 | Edge y uplift >0 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2019 | 1473 | 316 | 0.003597 | -0.256120 | -0.179256 | 0.076864 | 46.5190% | No |
| 2020 | 937 | 122 | 0.015147 | -0.150830 | -0.160268 | -0.009437 | 45.0820% | No |
| 2021 | 945 | 81 | -0.006384 | -0.051500 | 0.296906 | 0.348405 | 50.6173% | Sí |
| 2022 | 678 | 27 | 0.004001 | 0.053558 | -0.010220 | -0.063779 | 51.8519% | No |
| 2023 | 751 | 58 | -0.015953 | 0.350992 | 0.264120 | -0.086872 | 48.2759% | No |

Dentro de high-expansion se mantuvo el mismo q90 V7A del TRAIN completo. El baseline incluye todos los high-expansion elegibles del año. No se impusieron mínimos extra de muestra, magnitud o dominancia: los años con 27 y 58 seleccionados también se conservaron.

## Macro-promedios descriptivos

- Media simple del edge q90 de los cinco años: **-0.066708 ATR**.
- Media simple del uplift q90 de los cinco años: **-0.016957 ATR**.
- Peso exacto 1/5 por año; no son criterios adicionales ni sustituyen los pooled.

## Top features: diagnóstico descriptivo

Orden por promedio simple entre los cinco folds del gain normalizado de cada modelo. No mide causalidad ni acredita señal predictiva; no se usa para seleccionar variables o proponer otra etapa.

| Posición | Feature | Gain normalizado medio |
|---|---|---:|
| 1 | range_acceleration_5_vs_25 | 5.9247% |
| 2 | path_efficiency_30m_aligned | 5.9026% |
| 3 | v4a_percentile_bias_aligned | 5.7117% |
| 4 | momentum_5m_aligned_atr | 5.4590% |
| 5 | momentum_15m_aligned_atr | 5.3361% |
| 6 | v4a_predicted_total_atr | 5.1937% |
| 7 | breakout_overshoot_atr | 5.0699% |
| 8 | breakout_close_location_aligned | 5.0657% |
| 9 | rejection_from_favorable_extreme_atr | 5.0390% |
| 10 | v4a_expansion_percentile | 4.9739% |

## Ventanas y datos

| Año OOS | N TRAIN | N OOS | Purga TRAIN | Purga OOS |
|---|---:|---:|---:|---:|
| 2019 | 7622 | 5710 | 6 | 6 |
| 2020 | 13338 | 5757 | 6 | 7 |
| 2021 | 19101 | 5780 | 7 | 5 |
| 2022 | 24888 | 5685 | 5 | 0 |
| 2023 | 30578 | 5692 | 0 | 0 |

El horizonte original termina 600 minutos desde el cierre H1 y puede contener cierres/gaps; se conservó esa política de V6A. Los eventos se solapan y no son operaciones independientes. El diagnóstico no incluye costes, spread, slippage, SL/TP ni rentabilidad ejecutable.

## Artefactos conservados

Directorio completo: `C:\cTraderLogs\v7A\results_v7a_diagnostics\diag_v7a_20260913_155622_e9eb3e22`.

Contiene protocolo/config/código con snapshots y hashes, autorización y registro de reanudación, auditorías M1/eventos/linaje/sintéticas, matriz21features, targets separados, manifiesto de splits, cinco modelos y sus configuraciones, cinco CSV TRAIN, cinco CSV OOS, OOS conjunto, métricas por scope/año/deciles, gates, importancia de las21features, resumen, metadata y log. final_verification_v7a.json registra la verificación independiente y manifest_sha256.json cubre los artefactos finales.

**Decisión final: REJECTED. Trabajo detenido tras este informe V7A; no se diseña ni ejecuta V7B.**
