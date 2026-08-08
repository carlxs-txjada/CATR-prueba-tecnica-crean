# Bitácora 003: Hallazgo Crítico — Data Leakage en Proxy Target

```
ID: 003
Fecha: 2026-08-05
Tipo: HALLAZGO CRÍTICO
Agente: llm_judge_evaluator
Estado: EN PROCESO (corrección obligatoria)
```

## Descripción del Hallazgo

Durante la auditoría LLM-as-a-Judge (Dimensión D2: Rigor ML), se identificó que las variables `invesbot_saldo_actual` e `invesbot_meses_activo` participan **simultáneamente** en:

1. **La definición del proxy target** `target_propension_adopcion`:
   ```python
   has_invesbot = (df["invesbot_saldo_actual"] > 0) | (df["invesbot_meses_activo"] > 0)
   df["target_propension_adopcion"] = (has_invesbot | (has_inv & high_liquidity)).astype(int)
   ```

2. **El vector de features de entrada al clasificador** (a través de `get_feature_lists()` en `trainer.py`, que no excluye las columnas con prefijo `invesbot_`).

## Impacto

- **AUC-ROC artificialmente inflado**: El modelo obtiene 0.9999 porque está prediciendo a partir de las mismas variables que definen la etiqueta.
- **Métricas no generalizables**: El desempeño reportado no refleja capacidad predictiva real del modelo.
- **Credibilidad de la sustentación comprometida**: Un evaluador técnico detectaría este patrón inmediatamente.

## Causa Raíz

La función `get_feature_lists()` en `trainer.py` no filtra las features que participan en la construcción del target. Esto es un error de diseño del pipeline, no del modelo en sí.

## Acción Correctiva Requerida

1. **Excluir todas las features `invesbot_*`** del vector de entrada del clasificador.
2. **Re-entrenar** el modelo y reportar métricas corregidas.
3. **Verificar que `inversion_actual_total`** (que incluye `invesbot_saldo_actual`) también se excluya o se recalcule como `fidu_saldo_actual + cdt_saldo_actual` (sin Invesbot).

## Métrica Esperada Post-Corrección

Con la corrección, se espera un AUC-ROC en el rango **0.75–0.90**, lo cual es realista y defendible para un proxy target en un dominio bancario.

## Prioridad

**CRÍTICA** — Bloquea la validez de la Fase 5 (Auditoría Judge).
