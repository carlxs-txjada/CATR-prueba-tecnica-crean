"""
CREAN Business Operations & Architecture Alignment Module
Mapeo formal a los 7 procesos operativos de CREAN, cálculo de Data Drift (PSI/KS), definición de ANS/SLA y dimensionamiento del negocio.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, List


def calculate_psi(reference: np.ndarray, target: np.ndarray, num_buckets: int = 10) -> float:
    """
    Calcula el Índice de Estabilidad de la Población (Population Stability Index - PSI)
    para monitoreo de Data Drift.
    PSI < 0.10: Sin cambio significativo (Estable)
    0.10 <= PSI < 0.25: Cambio moderado (Alerta / Warning)
    PSI >= 0.25: Cambio significativo (Acción Re-entrenamiento Requerida)
    """
    percentiles = np.linspace(0, 100, num_buckets + 1)
    buckets = np.percentile(reference, percentiles)
    buckets[0] -= 1e-5
    buckets[-1] += 1e-5

    ref_counts, _ = np.histogram(reference, bins=buckets)
    target_counts, _ = np.histogram(target, bins=buckets)

    ref_pct = np.maximum(ref_counts / len(reference), 1e-4)
    target_pct = np.maximum(target_counts / len(target), 1e-4)

    psi_val = np.sum((target_pct - ref_pct) * np.log(target_pct / ref_pct))
    return float(psi_val)


def map_crean_processes() -> List[Dict[str, str]]:
    """
    Retorna la arquitectura conceptual mapeada a los 7 procesos oficiales de CREAN.
    """
    return [
        {
            "proceso_id": "P1",
            "nombre": "Conciliar transacciones y contabilidad",
            "descripcion_operativa": "Validación batch diaria y concilación continua de saldos y aportes procesados desde la App de Inversiones contra el core contable bancario.",
            "impacto_analitico": "Garantiza trazabilidad de saldos de entrada (`inversion_actual_total`) y consistencia contable pre/post transacción."
        },
        {
            "proceso_id": "P2",
            "nombre": "Gestionar ingresos y gastos",
            "descripcion_operativa": "Modelación del modelo de monetización (comisión sobre saldo administrado AUM %, fee transaccional) vs costos operativos de nube y scoring.",
            "impacto_analitico": "Permite estimar el margen neto operacional derivado del volumen proyectado a 12 meses."
        },
        {
            "proceso_id": "P3",
            "nombre": "Gestionar el uso del servicio",
            "descripcion_operativa": "Habilitación del flujo UX en la App con recomendaciones de inversión personalizadas según el score de propensión y perfil de riesgo del cliente.",
            "impacto_analitico": "Optimización del funnel de conversión y personalización de montos sugeridos de inversión inicial."
        },
        {
            "proceso_id": "P4",
            "nombre": "Administrar información",
            "descripcion_operativa": "Gobierno de datos, cumplimiento de Habeas Data, Feature Store automatizado en SQLite/Cloud y ciclo de vida de los datos del cliente.",
            "impacto_analitico": "Garantiza actualización mensual/diaria de la matriz de características y auditabilidad de variables."
        },
        {
            "proceso_id": "P5",
            "nombre": "Monitorear el servicio",
            "descripcion_operativa": "Supervisión continua del desempeño del modelo (AUC-ROC, PSI de variables clave, latencia de la API de inferencia) y tasa de adopción real.",
            "impacto_analitico": "Alerta automática para retrenamiento en caso de Data Drift (PSI >= 0.25) o degradación de métricas."
        },
        {
            "proceso_id": "P6",
            "nombre": "Afiliar / Desafiliar al servicio",
            "descripcion_operativa": "Flujo 100% digital de onboarding (KYC/AML) y proceso de retiro/cancelación ágil con encuesta de salida.",
            "impacto_analitico": "Feedback loop para enriquecer las características del modelo con motivos de desistimiento o rápida adopción."
        },
        {
            "proceso_id": "P7",
            "nombre": "Administrar el servicio (ANS / SLA)",
            "descripcion_operativa": "Atención oportuna de requerimientos dentro de acuerdos de nivel de servicio (ANS < 200ms para inferencia, tiempo de resolución soporte < 24h).",
            "impacto_analitico": "Monitoreo de disponibilidad del servicio analítico (99.9% uptime SLA)."
        }
    ]


def calculate_opportunity_sizing(df_scored: pd.DataFrame) -> Dict[str, Any]:
    """
    Dimensiona la oportunidad global de negocio para la nueva App de Inversiones CREAN.
    """
    total_clientes = len(df_scored)
    clientes_prioritarios_t1 = len(df_scored[df_scored["tier_comercial"].str.startswith("Tier 1")])
    clientes_prioritarios_t2 = len(df_scored[df_scored["tier_comercial"].str.startswith("Tier 2")])

    volumen_total_proyectado = df_scored["volumen_proyectado_12m"].sum()
    volumen_captacion_esperada = df_scored["valor_esperado_captacion"].sum()

    volumen_tier1_esperado = df_scored[df_scored["tier_comercial"].str.startswith("Tier 1")]["valor_esperado_captacion"].sum()
    volumen_tier2_esperado = df_scored[df_scored["tier_comercial"].str.startswith("Tier 2")]["valor_esperado_captacion"].sum()

    pct_volumen_top2_tiers = (volumen_tier1_esperado + volumen_tier2_esperado) / np.maximum(volumen_captacion_esperada, 1.0)

def get_crean_mermaid_diagram() -> str:
    """
    Retorna el diagrama de procesos en sintaxis Mermaid que modela el flujo de información,
    actores involucrados y puntos de decisión a través de los 7 procesos CREAN.
    """
    return """```mermaid
flowchart TD
    classDef actorStyle fill:#1F2937,stroke:#3B82F6,stroke-width:2px,color:#FFF;
    classDef processStyle fill:#111827,stroke:#10B981,stroke-width:2px,color:#FFF;
    classDef decisionStyle fill:#374151,stroke:#F59E0B,stroke-width:2px,color:#FFF;

    Client["👤 Cliente Bancario"] :::actorStyle
    CoreData["🗄️ Core Bancario & DBs (P4)"] :::processStyle
    ETLPipeline["⚙️ ETL & Feature Store (P4)"] :::processStyle
    FIS_Engine["🧠 Capa 1: Lógica Difusa FIS"] :::processStyle
    ML_Engine["🤖 Capa 2: Ensemble ML (Propensión)"] :::processStyle
    Vol_Engine["💰 Capa 3: Proyección + ML Tendencia"] :::processStyle
    Knapsack_Opt["🎯 Capa 4: Knapsack Optimizer"] :::processStyle
    Decision_Target["⚡ ¿Cliente Seleccionado (x_i = 1)?"] :::decisionStyle
    Onboarding["📲 P6: Afiliar / Onboarding App"] :::processStyle
    UX_Personalized["📱 P3: UX & Oferta Personalizada"] :::processStyle
    Monetization["💵 P2: Monetización & Fees AUM"] :::processStyle
    Reconciliation["📊 P1: Conciliación Diario/Batch"] :::processStyle
    Monitoring["🛡️ P5: Monitoreo & MLOps (PSI)"] :::processStyle
    SLA_Admin["⏱️ P7: Administración ANS (< 200ms)"] :::processStyle

    Client -->|1. Interacción Financiera| CoreData
    CoreData -->|2. Ingesta 7 DBs| ETLPipeline
    ETLPipeline -->|3. Features Limpias| FIS_Engine
    ETLPipeline -->|3. Features Limpias| ML_Engine
    ETLPipeline -->|3. Tendencia Temporal| Vol_Engine
    FIS_Engine -->|Score FIS| ML_Engine
    ML_Engine -->|Prob Adopción P_i| Knapsack_Opt
    Vol_Engine -->|Volumen Proyectado V_i| Knapsack_Opt
    Knapsack_Opt --> Decision_Target

    Decision_Target -->|SÍ| Onboarding
    Decision_Target -->|NO| CoreData

    Onboarding -->|Cliente Activo| UX_Personalized
    UX_Personalized -->|Aportes / Inversiones| Monetization
    Monetization -->|Libro Mayor| Reconciliation
    UX_Personalized -->|Métricas Telemetría| Monitoring
    Monitoring -->|Alerta PSI >= 0.25| ETLPipeline
    SLA_Admin -->|Uptime 99.9%| UX_Personalized
```"""

