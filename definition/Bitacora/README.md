# Bitácora de Razonamientos, Supuestos, Riesgos y Decisiones

Este directorio contiene la trazabilidad formal de todas las decisiones técnicas, supuestos asumidos, riesgos identificados y razonamientos del Comité de Expertos durante la ejecución del proyecto.

## Estructura

```
Bitacora/
├── README.md                              # Este archivo
├── 001_decision_proxy_target.md           # Definición del proxy target de adopción
├── 002_decision_arquitectura_hibrida.md   # Justificación de la arquitectura FIS + ML + Optimización
├── 003_hallazgo_data_leakage.md           # Hallazgo crítico y remediación del data leakage
├── 004_hallazgo_regresion_r2.md           # Diagnóstico del modelo de regresión R² = 0.00
└── NNN_*.md                               # Entradas futuras
```

## Formato de Entrada

Cada entrada de bitácora sigue el formato:

```
ID: NNN
Fecha: YYYY-MM-DD
Tipo: DECISIÓN | SUPUESTO | RIESGO | HALLAZGO | IMPACTO
Agente: expert_data_engineer | expert_ml_scientist | expert_business_ops | llm_judge_evaluator
Estado: ABIERTO | EN PROCESO | RESUELTO | ACEPTADO
```
