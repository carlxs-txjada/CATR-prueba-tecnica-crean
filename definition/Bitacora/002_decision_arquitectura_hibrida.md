# Bitácora 002: Justificación de la Arquitectura Híbrida (FIS + ML + Optimización)

```
ID: 002
Fecha: 2026-08-05
Tipo: DECISIÓN
Agente: expert_ml_scientist + Orquestador Humano
Estado: ACEPTADO
```

## Contexto

La prueba pide "construir uno o más modelos analíticos que permitan estimar la adopción y el potencial de inversión". No prescribe la técnica. La mayoría de candidatos optaría por un modelo de clustering (K-Means) o un clasificador supervisado estándar (Random Forest).

## Razonamiento de la Arquitectura Híbrida

### ¿Por qué no solo ML supervisado?

| Limitación | Impacto |
|:---|:---|
| El proxy target es una construcción sintética, no un ground truth | AUC inflado no refleja capacidad predictiva real |
| Los modelos de gradient boosting son cajas negras | En banca, los comités de riesgo exigen explicabilidad |
| ML no produce decisiones operativas directamente | Se necesita un puente entre scoring y acción comercial |

### ¿Por qué Lógica Difusa como Capa 1?

1. **Elimina la dependencia de un target binario**: El FIS opera sobre reglas de negocio formalizadas como conjuntos difusos, modelando la incertidumbre inherente al problema.
2. **Explicabilidad auditora**: Cada regla (ej. "SI liquidez ALTA Y sofisticación digital AVANZADA, ENTONCES propensión MUY ALTA") es comprensible por el equipo funcional de CREAN sin formación técnica.
3. **Complementariedad**: El score difuso enriquece el vector de features del modelo supervisado (ensemble de paradigmas).

### ¿Por qué Optimización Matemática como Capa 3?

1. **El problema de negocio es un problema de asignación**: CREAN tiene restricciones reales (presupuesto de campaña, capacidad de onboarding).
2. **El Knapsack binario tiene solución óptima demostrable** cuando los costos son homogéneos (ordenar por eficiencia $b_i / c_i$ es exacto).
3. **Traduce scores en decisiones concretas**: La salida $x_i \in \{0, 1\}$ es directamente accionable ("invitar / no invitar a este cliente").

## Decisión

Se implementa la **Arquitectura Híbrida de 3 Capas**:

```
Datos → [Capa 1: FIS] → Score Difuso → [Capa 2: LightGBM] → Prob + Volumen → [Capa 3: Knapsack] → Cohorte Óptima
```

## Impacto Esperado

- **Diferenciación técnica**: Posiciona la solución por encima de enfoques estándar (K-Means, Random Forest naïve).
- **Confianza del negocio**: Las reglas difusas se pueden presentar como "criterios del comité de inversiones" formalizados matemáticamente.
- **Decisión operativa directa**: El optimizador entrega una lista priorizada de clientes con ROI esperado.
