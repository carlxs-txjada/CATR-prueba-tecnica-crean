"""
Script para generar el Jupyter Notebook Máster Híbrido Integrado (v3 — Con Diagrama Mermaid & 4 Capas):
notebooks/CREAN_App_Inversiones_Master.ipynb
"""

import os
import json

NOTEBOOK_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "notebooks"))
os.makedirs(NOTEBOOK_DIR, exist_ok=True)
NOTEBOOK_PATH = os.path.join(NOTEBOOK_DIR, "CREAN_App_Inversiones_Master.ipynb")

cells = []

def add_md(content: str):
    cells.append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in content.split("\n")]
    })

def add_code(code: str):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.split("\n")]
    })

# --- TITULO & METODOLOGIA HIBRIDA 4 CAPAS ---
add_md(r"""# 📈 CREAN App de Inversiones - Solución Analítica Híbrida Máster Integrada (v3)

**Autor**: Antigravity (AI Agent Coordinador del Comité de Expertos)  
**Orquestador & Arquitecto**: Usuario (Humano)  
**Proyecto**: Prueba Técnica CREAN - App de Inversiones Bancarias  

---

## 🏛️ 1. Arquitectura Híbrida de 4 Capas (Remediada & Auditora)

### Contexto de Negocio & Reto Estratégico
Al tratarse del prelanzamiento de una App de Inversiones sin etiquetas históricas directas ("adoptó / no adoptó"), estructuramos una **Arquitectura Híbrida en 4 Capas**:

1. **Capa 1: Inferencia Difusa (Mamdani/Sugeno FIS)**:  
   Modelo de **Caja Blanca** interpretable que fuzzifica Liquidez, Sofisticación Digital y Capacidad de Ahorro para derivar un *Score Difuso* $P_i^{\text{fuzzy}} \in [0, 100]$.
2. **Capa 2: Ensemble ML Supervisado (Sin Data Leakage)**:  
   Stacked Ensemble (LightGBM + XGBoost con Meta-learner de LogReg) sobre features limpias (excluyendo la variable proxy de las entradas) + score FIS de Capa 1.
3. **Capa 3: Proyección Financiera + ML de Tendencia Temporal**:  
   - **Fase 3A**: Proyección base determinística $V_i^{\text{base}} = \text{inversión\_actual} + \alpha \cdot \text{ahorro\_anual}$.
   - **Fase 3B**: Ajuste ML por tendencia temporal $\Delta_i^{\text{ML}}$ (saldo actual vs prom_6m).
4. **Capa 4: Optimización Matemática (Binary Knapsack Optimization)**:  
   Programación Lineal Entera/Voraz que selecciona la cohorte óptima $x_i \in \{0, 1\}$ bajo restricciones de presupuesto $B$ y capacidad $K$:
   $$\max_{x} \sum_{i=1}^{N} (P_i \cdot V_i \cdot x_i) \quad \text{s.a.} \quad \sum C_i x_i \le B, \quad \sum x_i \le K$$
""")

# --- SETUP ENTORNO ---
add_md("## 🛠️ 2. Configuración del Entorno e Ingesta de Datos")

add_code("""import os
import sys
import numpy as np
import pandas as pd
import sqlite3
import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_engineering.pipeline import build_consolidated_dataset
from src.ml_modeling.fuzzy_inference import apply_fuzzy_inference_system
from src.ml_modeling.trainer import train_propensity_model, train_volume_model, assign_commercial_tiers, predict_propensity
from src.ml_modeling.optimizer import optimize_campaign_launch
from src.business_ops.process_architecture import map_crean_processes, get_crean_mermaid_diagram, calculate_psi

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
pd.set_option('display.max_columns', 50)
pd.set_option('display.float_format', lambda x: '%.2f' % x)

print("Entorno híbrido v3 configurado exitosamente.")
""")

# --- ETL ---
add_md("### Ingesta y Transformación de Datos (ETL Pipeline v2)")

add_code("""df_features = build_consolidated_dataset()
print("Dataset Consolidado con Features de Tendencia:")
display(df_features.head())
""")

# --- CAPA 1: FIS ---
add_md(r"""## 🧠 3. Capa 1: Sistema de Inferencia Difusa (Mamdani/Sugeno FIS)

El FIS fuzzifica Liquidez, Sofisticación y Capacidad de Ahorro sin data leakage.
""")

add_code("""df_fuzzy = apply_fuzzy_inference_system(df_features)

plt.figure(figsize=(10, 4))
sns.histplot(df_fuzzy['score_propension_difuso'], kde=True, bins=30, color='teal')
plt.title('Distribución del Score de Propensión Difuso (FIS Mamdani/Sugeno)')
plt.xlabel('Score Difuso (0 - 100)')
plt.ylabel('Cantidad de Clientes')
plt.show()

print(f"Score Difuso Promedio: {df_fuzzy['score_propension_difuso'].mean():.2f} / 100")
""")

# --- CAPA 2: ML CLASIFICACION ---
add_md("## 🤖 4. Capa 2: Ensemble ML de Propensión (Sin Leakage)")

add_code("""prop_results = train_propensity_model(df_fuzzy)

print("\nMétricas Ensemble en Test:")
for k, v in prop_results['metrics'].items():
    print(f" - {k.upper()}: {v:.4f}")

print("\nAnálisis de Deciles de Adopción (Lift Chart):")
display(prop_results['decil_summary'])
""")

# --- CAPA 3: VOLUMEN ML ---
add_md("## 💰 5. Capa 3: Volumen de Inversión (Proyección Base + ML Tendencia)")

add_code("""vol_results = train_volume_model(df_fuzzy)

print("\nMétricas ML Tendencia:")
for k, v in vol_results['metrics'].items():
    if 'r2' in k:
        print(f" - {k.upper()}: {v:.4f}")
    else:
        print(f" - {k.upper()}: ${v:,.2f}")

df_scored = assign_commercial_tiers(df_fuzzy, prop_results, vol_results)
display(df_scored[['numero_id', 'score_propension_difuso', 'prob_adopcion', 'volumen_base_12m', 'delta_ml_tendencia', 'volumen_proyectado_12m', 'tier_comercial']].head())
""")

# --- CAPA 4: OPTIMIZACIÓN ---
add_md(r"""## 🎯 6. Capa 4: Optimización Matemática (Binary Knapsack Optimization)

Maximización del retorno de captación bajo restricciones de presupuesto $B = \$50,000,000$ COP y capacidad $K = 15,000$ clientes.
""")

add_code("""opt_results = optimize_campaign_launch(
    df_scored,
    budget_B=50_000_000,
    max_capacity_K=15_000,
    cost_per_client_C=15_000,
    use_fuzzy=True
)

df_final = opt_results['df_opt']

print("\n--- RESULTADOS DE OPTIMIZACIÓN ---")
print(f" - Clientes Seleccionados: {opt_results['selected_count']:,}")
print(f" - Presupuesto Utilizado: ${opt_results['total_cost']:,.0f} / ${opt_results['budget_B']:,.0f}")
print(f" - Captación Esperada Total: ${opt_results['total_expected_return']:,.0f}")
print(f" - ROI Esperado: {opt_results['roi']:.2f}x")
""")

# --- MODELO CONCEPTUAL MERMAID & PROCESOS CREAN ---
add_md(r"""## ⚙️ 7. Modelo Conceptual & Diagrama de Procesos CREAN

Diagrama formal de procesos en sintaxis Mermaid que evidencia el flujo de información, los actores involucrados y los puntos de decisión soportando los 7 procesos de CREAN:
""")

add_code("""# Diagrama Mermaid de Procesos CREAN
mermaid_diagram = get_crean_mermaid_diagram()
print(mermaid_diagram)

# Mapeo a los 7 Procesos CREAN
df_procesos = pd.DataFrame(map_crean_processes())
display(df_procesos)
""")

# --- CONCLUSIONES ---
add_md("""## 📌 8. Conclusiones para la Sustentación Ejecutiva (20 Minutos)

1. **Rigor Cuantitativo e Interpretabilidad**: La solución combina la caja blanca (Lógica Difusa) con el poder predictivo del ML ensemble sin data leakage.
2. **Optimización con Restricciones Reales**: Asignación eficiente del presupuesto de campaña maximizando el retorno esperado bajo límites operativos de onboarding.
3. **Integración Transparente**: Alineación 100% con los 7 procesos operativos de CREAN y soporte MLOps mediante monitoreo continuo de Data Drift (PSI).
""")

notebook_json = {
    "cells": cells,
    "metadata": {
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 2
}

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    json.dump(notebook_json, f, indent=2)

print(f"Jupyter Notebook Máster v3 re-generado exitosamente en: {NOTEBOOK_PATH}")
