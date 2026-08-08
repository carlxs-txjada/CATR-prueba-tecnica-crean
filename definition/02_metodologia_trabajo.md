# Metodología de Trabajo: Comité de Expertos con Arquitectura Híbrida

## 1. Marco Metodológico

Se adopta una metodología de **Comité de Expertos Multi-Agente** con separación estricta de responsabilidades, revisión entre pares y verificación automatizada mediante el patrón **LLM-as-a-Judge**. La solución técnica se estructura como una **Arquitectura Híbrida de 3 Capas** que combina paradigmas complementarios de modelado analítico.

## 2. Gobernanza y Roles

```
                  ┌──────────────────────────────────────────────┐
                  │       ORQUESTADOR HUMANO (Arquitecto)        │
                  │   Aprobación de gates, decisiones de diseño  │
                  └──────────────────────┬───────────────────────┘
                                         │
                  ┌──────────────────────┴───────────────────────┐
                  │     COORDINADOR TÉCNICO (Antigravity AI)     │
                  │   Ejecución, coordinación, documentación     │
                  └──────────────────────┬───────────────────────┘
                                         │
 ┌───────────────────┬───────────────────┼───────────────────┬───────────────────┐
 │                   │                   │                   │                   │
 ▼                   ▼                   ▼                   ▼                   ▼
┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐
│    DATA     │  │     ML      │  │  BUSINESS   │  │     UI      │  │  LLM-AS-A   │
│  ENGINEER   │  │  SCIENTIST  │  │    OPS      │  │ DASHBOARD   │  │    JUDGE    │
└─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘  └─────────────┘
```

| Rol | Skills Asociadas | Artefactos de Salida |
|:---|:---|:---|
| `expert_data_engineer` | `crean-data-pipeline`, `planning-and-task-breakdown`, `code-review-and-quality` | `src/data_engineering/pipeline.py`, `data/consolidated_features.parquet` |
| `expert_ml_scientist` | `crean-ml-modeling`, `doubt-driven-development`, `performance-optimization` | `src/ml_modeling/fuzzy_inference.py`, `src/ml_modeling/trainer.py`, `src/ml_modeling/optimizer.py`, `models/*.pkl` |
| `expert_business_ops` | `crean-business-ops`, `documentation-and-adrs`, `spec-driven-development` | `src/business_ops/process_architecture.py`, `definition/` |
| `expert_ui_dashboard` | `frontend-ui-engineering`, `observability-and-instrumentation` | `src/dashboard/app.py` |
| `llm_judge_evaluator` | `llm-as-a-judge` | Auditorías cuantitativas en `definition/Bitacora/` |

## 3. Arquitectura Híbrida de 3 Capas

### Capa 1: Sistema de Inferencia Difusa (FIS — Mamdani/Sugeno)

**Por qué**: Ante la ausencia de etiquetas reales de adopción, un sistema de lógica difusa ofrece:
- **Interpretabilidad total** ("caja blanca"): cada regla es legible por el equipo funcional.
- **Modelado de incertidumbre** sin requerir variable target binaria.
- **Diferenciación competitiva** respecto a enfoques simplistas (K-Means, Random Forest con targets inventados).

**Qué produce**: Un score continuo $\in [0, 100]$ que representa el grado de propensión a la adopción.

### Capa 2: Modelos Supervisados de Machine Learning

**Por qué**: Los modelos de gradient boosting (LightGBM) capturan interacciones no lineales complejas entre features que el FIS no modela explícitamente.

**Qué produce**:
- Probabilidad calibrada $\hat{p}_i \in [0, 1]$ de adopción (clasificación).
- Volumen proyectado $\hat{V}_i \geq 0$ a 12 meses (regresión/proyección financiera).

### Capa 3: Modelo de Optimización Matemática

**Por qué**: Traduce los scores analíticos en **decisiones operativas concretas** bajo restricciones reales de presupuesto y capacidad.

**Qué produce**: Vector de decisión binario $x_i \in \{0, 1\}$ que identifica la cohorte óptima de lanzamiento.

## 4. Flujo de Ejecución (Pipeline Secuencial)

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   FASE 1     │───▶│   FASE 2     │───▶│   FASE 3     │───▶│   FASE 4     │───▶│   FASE 5     │
│ ETL Pipeline │    │ FIS + ML     │    │ Business Ops │    │ Dashboard UI │    │ Auditoría    │
│              │    │ + Optimizer  │    │ & MLOps      │    │              │    │ Judge        │
└──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘    └──────────────┘
      │                    │                   │                   │                   │
      ▼                    ▼                   ▼                   ▼                   ▼
  consolidated         models/             definition/         Streamlit App      Puntaje ≥ 8.5
  _features.parquet    *.pkl               + Bitacora/                             verificado
```

## 5. Gates de Calidad

| Gate | Criterio de Paso | Verificador |
|:---|:---|:---|
| G1: ETL | 0 claves nulas, 860,223 registros, 59+ columnas | `expert_data_engineer` |
| G2: Modelos | AUC-ROC ≥ 0.80 (sin leakage), R² > 0 o proyección financiera válida | `expert_ml_scientist` |
| G3: Negocio | Tiers coherentes, ROI realista, cobertura 7 procesos CREAN | `expert_business_ops` |
| G4: Dashboard | Filtros funcionales, simulador operativo, gráficos renderizados | `expert_ui_dashboard` |
| G5: Auditoría | Score ponderado ≥ 8.5/10, ninguna dimensión < 7.0/10 | `llm_judge_evaluator` |

## 6. Criterios de Éxito del Proyecto

1. Notebook Máster ejecutable end-to-end sin errores.
2. Auditoría LLM-as-a-Judge aprobada (≥ 8.5/10).
3. Dashboard interactivo funcional con Streamlit.
4. Documentación formal de supuestos, riesgos y decisiones en `definition/Bitacora/`.
5. Sustentación estructurada para 20 minutos (técnica + negocio).
