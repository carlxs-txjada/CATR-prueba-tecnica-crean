# Bitácora 001: Definición del Proxy Target de Adopción

```
ID: 001
Fecha: 2026-08-05
Tipo: DECISIÓN + SUPUESTO
Agente: expert_ml_scientist
Estado: ACEPTADO (con corrección pendiente de leakage — ver 003)
```

## Contexto

La prueba técnica establece que CREAN se encuentra "preparando el lanzamiento" de una nueva App de Inversiones. Esto implica que **no existe registro histórico de adopción real**. No hay variable binaria `adoptó_app = 1/0`.

## Razonamiento

Se evaluaron tres alternativas para definir el target:

| Alternativa | Descripción | Ventaja | Desventaja |
|:---|:---|:---|:---|
| A. Unsupervised (K-Means) | Segmentación sin target, inferir clusters "propensos" | No requiere proxy | No produce scoring de probabilidad |
| B. Proxy binario rígido | `target = 1` si tiene algún producto de inversión | Simple | Pierde matiz: tener CDT ≠ propensión digital |
| C. **Proxy compuesto (elegido)** | `target = 1` si tiene Invesbot OR (inversión > 0 AND liquidez ≥ 2M) | Captura comportamiento digital + financiero | Requiere validación post-lanzamiento |

## Decisión Tomada

Se eligió la **Alternativa C** porque:
1. **Invesbot es el análogo funcional más cercano** a la nueva App de Inversiones (ambos son servicios digitales automatizados de inversión).
2. **La condición compuesta** (inversión > 0 AND liquidez ≥ 2M) amplía la cobertura más allá de los 5,214 usuarios de Invesbot, reduciendo el desbalance de clases.
3. **El umbral de 2M COP** se calibró al percentil ~60 de la distribución de `liquidez_total`, buscando un balance entre sensibilidad y especificidad.

## Supuestos Asociados

- **S-01**: La interacción con Invesbot es señal válida de propensión a adoptar servicios digitales de inversión.
- **S-06**: El umbral de liquidez de 2M COP es aproximadamente correcto. Deberá recalibrarse con datos reales.

## Riesgo Residual

- **R-01**: Si la nueva App se dirige a un perfil significativamente distinto al de Invesbot (ej. inversores pasivos vs. activos), el proxy estará sesgado. Mitigación: validación A/B post-lanzamiento y retrenamiento con datos reales.
