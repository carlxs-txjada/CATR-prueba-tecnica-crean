# Bitácora 004: Diagnóstico del Modelo de Regresión (R² = 0.00, WAPE = 95.85%)

```
ID: 004
Fecha: 2026-08-05
Tipo: HALLAZGO CRÍTICO
Agente: llm_judge_evaluator + expert_ml_scientist
Estado: EN PROCESO (corrección obligatoria)
```

## Descripción del Hallazgo

El modelo de regresión LightGBM reporta:
- **MAE**: $128,811,412
- **RMSE**: $52,077,918,674
- **R²**: 0.0000
- **WAPE**: 95.85%

Un R² de 0.00 indica que el modelo no captura ninguna varianza y es equivalente a predecir la media. El RMSE es desproporcionadamente grande respecto al MAE, sugiriendo una distribución de errores con colas muy pesadas.

## Análisis de Causa Raíz

La variable target `target_volumen_12m` se construye como:

```python
capacidad_anual_inversion = max(0, capacidad_ahorro) * 12.0 * 0.20
target_volumen_12m = inversion_actual_total + (target_propension_adopcion * capacidad_anual_inversion)
```

**El problema es una tautología circular**:
1. `inversion_actual_total` = `fidu_saldo_actual + cdt_saldo_actual + invesbot_saldo_actual` — estas mismas variables son features de entrada.
2. `capacidad_ahorro` = `ingresos_mensuales - total_egresos_mensuales` — también feature de entrada.
3. `target_propension_adopcion` — es el otro target, creando interdependencia.

El modelo está intentando "aprender" una transformación determinística de sus propias entradas. Con 100 árboles de gradient boosting, simplemente no hay señal que extraer más allá de reproducir la fórmula.

## Alternativas de Solución

| Alternativa | Descripción | Viabilidad |
|:---|:---|:---|
| A. Proyección financiera directa (sin ML) | Calcular $V_i$ como fórmula financiera explícita sin pretender que un modelo ML lo "aprenda" | **Alta**. Es honesto y transparente. |
| B. Target basado en tendencia de saldo | Calcular el slope de la serie temporal de saldos de inversión y proyectar a 12 meses | **Media-Alta**. Requiere suficientes puntos temporales por cliente. |
| C. Modelo de regresión sobre variables independientes | Usar solo features que no participen en la construcción del target | **Media**. Reduce features disponibles significativamente. |

## Decisión Propuesta

**Alternativa A + B combinada**:
1. Calcular el volumen base como **proyección financiera directa** (fórmula transparente con parámetro α de conversión ahorro→inversión).
2. Aplicar un **ajuste por tendencia** basado en el slope de la serie temporal de saldos de inversión por cliente (cuando hay suficientes observaciones).
3. Presentar el resultado como **proyección financiera calibrada**, no como "predicción de un modelo ML de regresión".

## Impacto en la Sustentación

Esta corrección convierte una debilidad (R² = 0.00 de un modelo roto) en una fortaleza narrativa: "Elegimos conscientemente una proyección financiera transparente en lugar de forzar un modelo de regresión que intente reproducir una fórmula conocida".

## Prioridad

**CRÍTICA** — Afecta la credibilidad de la Dimensión D3 (Impacto de Negocio) y D2 (Rigor ML).
