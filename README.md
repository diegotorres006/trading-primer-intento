# 🧪 Trading Algorítmico — Primer Intento (Evolución V1 a V8A)

[![Domain](https://img.shields.io/badge/Domain-Quantitative%20Trading-blue.svg)](#)
[![Versions](https://img.shields.io/badge/Iterations-V1%20to%20V8A-orange.svg)](#)

## 📌 Ideas Base
El **Primer Intento** nació con el objetivo de construir un sistema cuantitativo multi-estrategia desde cero (`v1` hasta `v8A`), probando secuencialmente:
- Modelado de excursión (`v4A`) y sesgo direccional (`v4B`).
- Features multi-temporalidad (`v5A`) y microestructura M1 (`v5B`).
- Confirmación de ruptura y expansión (`v6A`, `v7A`, `v8A`).

---

## ❌ Por qué falló
- **Sobreajuste (Overfitting) por exceso de iteraciones:** Al agregar capas y reglas sobre el mismo conjunto de datos históricos sin un protocolo estricto de congelamiento Out-of-Sample (OOS), los resultados en desarrollo no se sostenían fuera de muestra.
- **Complejidad creciente sin ventaja estadística real:** Muchas variantes mejoraban métricas en papel pero dependían de supuestos de ejecución poco realistas.

---

## 💡 Qué se aprendió
1. **Separación estricta IS / OOS:** Nunca optimizar ni ajustar parámetros viendo los datos de validación/test.
2. **Simplicidad antes que complejidad:** Agregar más indicadores o filtros no corrige una hipótesis base débil.
3. **Necesidad de un protocolo congelado:** Este aprendizaje dio origen al diseño de protocolos formales en el Segundo Intento.

---

## 📁 Estructura
- `v1/` a `v8A/` — Iteraciones progresivas de investigación y prototipos.
- `RESUMEN_PRIMER_INTENTO.html` — Resumen visual de resultados y hallazgos.
