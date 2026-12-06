# V8A — Especificación de adquisición e integridad: TRUE TICK MICROSTRUCTURE

**Estado:** especificación únicamente; V8A no está autorizada para exportación ni ejecución.  
**Mercado:** EURUSD de la misma cuenta/servidor Pepperstone-cTrader que origine el histórico.  
**Universo temporal permitido:** solo DEVELOPMENT, desde el arranque causal que resulte necesario y **nunca después de 2023-12-31 23:59:59.9999999 UTC**. VALIDATION 2024 y TEST 2025–2026 están excluidos.

## 1. Tipo de histórico requerido

Se necesita el histórico nativo de **quotes tick-by-tick Bid/Ask de EURUSD** entregado por el servidor cTrader/Pepperstone: un registro por `Tick` histórico, con el par Bid y Ask que expone ese `Tick`. No se requieren barras, ticks agregados (Tick50, etc.), precios medios, ni ticks reconstruidos desde M1.

La API oficial `MarketData.GetTicks(symbolName)` devuelve una colección `Ticks`; `LoadMoreHistory()` añade ticks históricos al principio y `GetServerFirstTime()` expone el primer instante disponible en servidor. Cada `Tick` oficial contiene únicamente `Time`, `Bid` y `Ask`. Fuente: [MarketData](https://help.ctrader.com/ctrader-algo/references/MarketData/MarketData/), [Ticks](https://help.ctrader.com/ctrader-algo/references/MarketData/Ticks/Ticks/) y [Tick](https://help.ctrader.com/ctrader-algo/references/MarketData/Ticks/Tick/).

**Semántica obligatoria:** cada fila es un *quote update* atómico Bid/Ask tal como lo devuelve el objeto `Tick`; no debe etiquetarse como operación ejecutada, trade tick, actualización solo-Bid o solo-Ask. La documentación no expone un campo que identifique cuál lado cambió ni un tipo de evento: `event_type` será siempre `QUOTE_BID_ASK` (valor derivado de esta especificación, no campo de API) y `api_tick_type` será vacío.

## 2. Cobertura y límite causal

- Objetivo mínimo: todos los ticks disponibles desde una fecha `feature_warmup_start_utc` anterior al primer evento DEVELOPMENT que vaya a requerir historia causal, hasta `2023-12-31 23:59:59.9999999 UTC` inclusive.
- `feature_warmup_start_utc` se fijará antes de exportar cuando exista el protocolo V8A; debe cubrir la mayor ventana retrospectiva de feature más el margen para construirla. No se infiere ni se diseña aquí.
- Si el servidor no alcanza esa fecha, registrar `TO_VERIFY_DURING_EXPORT`, el primer tick real y la insuficiencia; no sustituirlo con otro proveedor ni rellenar.
- El límite superior se aplica al tick, no solo al nombre de archivo: se descarta/rechaza cualquier fila `>= 2024-01-01T00:00:00Z`.

## 3. Formato CSV canónico

**Revisión de almacenamiento (2026-09-14):** el CSV físico mensual contiene exclusivamente las cuatro columnas variables siguientes. `spread` se deriva exactamente como `ask-bid`; `timestamp_precision`, `event_type`, `api_tick_type`, `symbol` y `source_server` se guardan una sola vez como metadata en manifest/auditoría. Este cambio no modifica reglas causales ni de integridad.

CSV UTF-8 sin BOM, LF, coma, cabecera exacta y valores invariant-culture (`.` decimal). No redondear precio ni tiempo.

```text
timestamp_utc,sequence_in_timestamp,bid,ask
```

| Columna | Tipo / representación | Regla |
|---|---|---|
| `timestamp_utc` | string ISO-8601 UTC, `yyyy-MM-ddTHH:mm:ss.fffffffZ` | Conversión de `Tick.Time` a UTC; conservar los 7 dígitos .NET (100 ns) si la API los entrega. |
| `sequence_in_timestamp` | entero sin signo, base 0 | Orden de llegada/índice estable dentro de iguales `timestamp_utc`; nunca se recalcula ordenando por precio. |
| `bid`, `ask` | decimal string, sin notación científica | Precios exportados sin redondeo. |

El manifest/auditoría debe contener: `timestamp_precision` efectiva, `event_type=QUOTE_BID_ASK`, `api_tick_type` vacío/no expuesto, símbolo exacto y `source_server` (o `TO_VERIFY_DURING_EXPORT` si no puede obtenerse). `spread` es derivado, no un campo histórico independiente.

## 4. Lo que no debe afirmarse

No hay base en el objeto `Tick` documentado para exportar o inferir:

- volumen negociado real, volumen por tick, tamaño de trade o VWAP;
- agresor comprador/vendedor, dirección de trade o clasificación buy/sell;
- transacciones de mercado subyacente (FX spot OTC no es una cinta centralizada);
- historial de order book/DOM, profundidades, colas, órdenes o cancelaciones;
- latencia de red, timestamp de recepción local ni secuencia global de mercado;
- cuál de Bid/Ask cambió dentro de una actualización.

`MarketData.GetMarketDepth()` expone profundidad de mercado, pero esta especificación no la solicita y la documentación no garantiza un histórico de DOM recuperable. Cualquier disponibilidad/retención de ticks del servidor Pepperstone, nombre exacto del símbolo, precisión temporal efectiva y completitud 2016–2023 es **TO_VERIFY_DURING_EXPORT**.

## 5. Alineación causal con eventos existentes

Definir cada instante de predicción en UTC con precisión compatible con el evento fuente:

| Evento | Instante de predicción `T` | Ticks observables |
|---|---|---|
| Señal H1 | instante exacto en que la H1 queda cerrada y la señal queda disponible | solo ticks estrictamente anteriores a `T`; el cierre de barra no autoriza usar ticks posteriores. |
| Minuto de breakout | instante exacto causal definido por el protocolo de detección dentro de M1, no el final retrospectivo del minuto | solo ticks anteriores a ese instante. |
| Entrada V7A | instante exacto de entrada ya registrado | solo ticks estrictamente anteriores a ese instante. |
| Feature V8A futura | `T_feature`, congelado por protocolo | solo ticks con `(timestamp_utc, sequence_in_timestamp) < cutoff(T_feature)`. |

Regla por defecto segura: si el instante externo solo tiene resolución de minuto/H1 o no puede ordenar ticks del mismo timestamp, su cutoff es **estrictamente antes** de `T`; ningún tick con timestamp igual se admite. Solo un protocolo posterior con un `sequence_in_timestamp` del evento documentado podrá permitir ticks iguales anteriores en el orden estable. Nunca usar un tick de entrada ni posterior para formar su predicción.

No buscar hacia adelante el siguiente tick para completar Bid, Ask, spread, estado o una ventana: ausencia de tick significa ausencia de observación; la feature futura deberá tratarla causalmente.

## 6. Orden, duplicados y auditorías obligatorias

Antes de aceptar cada partición y el conjunto total:

1. Verificar orden no decreciente por `(timestamp_utc, sequence_in_timestamp)` y secuencia 0..n-1 dentro de cada timestamp. Preservar la secuencia cargada por API; no reordenar por Bid/Ask.
2. Contar, no eliminar silenciosamente, duplicados exactos `(timestamp,bid,ask)` y duplicados de timestamp. Los primeros pueden ser ticks legítimos; informar conteo y tasa.
3. Exigir `bid > 0`, `ask > 0`, finitos, `ask >= bid` y `spread >= 0`; rechazar filas inválidas, sin corregirlas. Reportar valores extremos de spread en precio y pips, umbrales predeclarados en el manifest/auditoría.
4. Calcular gaps entre ticks, informar máximos y conteos por umbrales predeclarados, separados por cierres de mercado cuando aplique; no rellenarlos.
5. Informar por año y mes: primera/última marca, filas, días con ticks y cobertura solicitada. Verificar primer tick del conjunto, último tick, UTC y ausencia absoluta de 2024+.
6. Medir precisión temporal efectiva: fracción de timestamps repetidos y menor incremento positivo observado; no confundir representación .NET con resolución real del feed.
7. Verificar continuidad de exportación entre lotes/páginas: no overlap accidental, no huecos en la unión, y conteo esperado de ticks cargados frente a filas escritas, incluidos los descartados solo por límites temporales.
8. Repetir una muestra determinista de meses y comparar secuencia completa `(Time,Bid,Ask)` contra una segunda carga del servidor; documentar si el servidor revisa histórico. Guardar hash de cada CSV y hash encadenado del manifest.

El exportador posterior deberá producir un informe de auditoría; cualquier fallo de orden, integridad Bid/Ask, alcance temporal o hash deja el dataset `INSUFFICIENT_DATA`/no aceptado, no "arreglado" con interpolación.

## 7. Particionado, manifest y reproducibilidad

No crear un CSV único. Particionar por **año/mes UTC**:

```text
C:\cTraderLogs\v8A\tick_data\EURUSD\year=YYYY\month=MM\EURUSD_ticks_YYYY_MM.csv
C:\cTraderLogs\v8A\tick_data\EURUSD\manifest_v8a_ticks.json
C:\cTraderLogs\v8A\tick_data\EURUSD\audit_v8a_ticks.md
```

El manifest, creado al ejecutar una exportación futura, debe contener versión de especificación, fecha/hora de exportación UTC, broker/servidor/cuenta no sensible, símbolo exacto, rango solicitado y real, timezone, precisión observada, versión de cTrader/Automate si disponible, política de orden/duplicados, por archivo: ruta, rango primero/último, filas, bytes, SHA256 y conteos de anomalías. Debe incluir SHA256 del manifest final y una lista ordenada de hashes de particiones para detectar pérdida, reordenamiento o alteración. Un rerun comparable verifica iguales hashes o explica formalmente cualquier revisión del servidor.

## 8. Volumen estimado y riesgos operativos

No se procesa ni descarga ahora. EURUSD tick-by-tick de ocho años puede razonablemente producir decenas a cientos de millones de filas; aun con cuatro columnas, los CSV pueden ocupar decenas de GB y, según actividad/precisión textual, potencialmente más. Conservar meses individuales reduce RAM y permite reintentos verificables. El exportador futuro debe transmitir/escribir por partición/lote, nunca acumular 2016–2023 completo en RAM; prever espacio libre holgado para CSV, manifest, auditoría y archivos temporales. La cifra real de filas, bytes y disponibilidad sigue siendo **TO_VERIFY_DURING_EXPORT**.

## 9. Criterio de aceptación de adquisición futura

Solo será utilizable para una futura fase autorizada si: el servidor confirma cobertura suficiente hasta 2023, no existe fila 2024+, las auditorías pasan o documentan limitaciones sin ocultarlas, y hashes/manifest permiten reproducir exactamente el material exportado. Esta especificación no autoriza construir features, diseñar V8A, descargar, programar ni ejecutar ningún análisis.
