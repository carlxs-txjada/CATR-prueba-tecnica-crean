#!/usr/bin/env python
# coding: utf-8

# # 📈 CREAN App de Inversiones - Solución Analítica Híbrida Máster Integrada (v3)
# 
# **Autor**: Antigravity (AI Agent Coordinador del Comité de Expertos)  
# **Orquestador & Arquitecto**: Usuario (Humano)  
# **Proyecto**: Prueba Técnica CREAN - App de Inversiones Bancarias  
# 
# ---
# 
# ## 🏛️ 1. Arquitectura Híbrida de 4 Capas (Remediada & Auditora)
# 
# ### Contexto de Negocio & Reto Estratégico
# Al tratarse del prelanzamiento de una App de Inversiones sin etiquetas históricas directas ("adoptó / no adoptó"), estructuramos una **Arquitectura Híbrida en 4 Capas**:
# 
# 1. **Capa 1: Inferencia Difusa (Mamdani/Sugeno FIS)**:  
#    Modelo de **Caja Blanca** interpretable que fuzzifica Liquidez, Sofisticación Digital y Capacidad de Ahorro para derivar un *Score Difuso* $P_i^{\text{fuzzy}} \in [0, 100]$.
# 2. **Capa 2: Ensemble ML Supervisado (Sin Data Leakage)**:  
#    Stacked Ensemble (LightGBM + XGBoost con Meta-learner de LogReg) sobre features limpias (excluyendo la variable proxy de las entradas) + score FIS de Capa 1.
# 3. **Capa 3: Proyección Financiera + ML de Tendencia Temporal**:  
#    - **Fase 3A**: Proyección base determinística $V_i^{\text{base}} = \text{inversión\_actual} + \alpha \cdot \text{ahorro\_anual}$.
#    - **Fase 3B**: Ajuste ML por tendencia temporal $\Delta_i^{\text{ML}}$ (saldo actual vs prom_6m).
# 4. **Capa 4: Optimización Matemática (Binary Knapsack Optimization)**:  
#    Programación Lineal Entera/Voraz que selecciona la cohorte óptima $x_i \in \{0, 1\}$ bajo restricciones de presupuesto $B$ y capacidad $K$:
#    $$\max_{x} \sum_{i=1}^{N} (P_i \cdot V_i \cdot x_i) \quad \text{s.a.} \quad \sum C_i x_i \le B, \quad \sum x_i \le K$$
# 
# 

# ## 🛠️ 2. Configuración del Entorno e Ingesta de Datos
# 

# In[ ]:


import os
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



# ### Ingesta y Transformación de Datos (ETL Pipeline v2)
# 

# In[ ]:


df_features = build_consolidated_dataset()
print("Dataset Consolidado con Features de Tendencia:")
display(df_features.head())



# ## 🧠 3. Capa 1: Sistema de Inferencia Difusa (Mamdani/Sugeno FIS)
# 
# El FIS fuzzifica Liquidez, Sofisticación y Capacidad de Ahorro sin data leakage.
# 
# 

# In[ ]:


df_fuzzy = apply_fuzzy_inference_system(df_features)

plt.figure(figsize=(10, 4))
sns.histplot(df_fuzzy['score_propension_difuso'], kde=True, bins=30, color='teal')
plt.title('Distribución del Score de Propensión Difuso (FIS Mamdani/Sugeno)')
plt.xlabel('Score Difuso (0 - 100)')
plt.ylabel('Cantidad de Clientes')
plt.show()

print(f"Score Difuso Promedio: {df_fuzzy['score_propension_difuso'].mean():.2f} / 100")



# ## 🤖 4. Capa 2: Ensemble ML de Propensión (Sin Leakage)
# 

# In[ ]:


prop_results = train_propensity_model(df_fuzzy)

print("
Métricas Ensemble en Test:")
for k, v in prop_results['metrics'].items():
    print(f" - {k.upper()}: {v:.4f}")

print("
Análisis de Deciles de Adopción (Lift Chart):")
display(prop_results['decil_summary'])



# ## 💰 5. Capa 3: Volumen de Inversión (Proyección Base + ML Tendencia)
# 

# In[ ]:


vol_results = train_volume_model(df_fuzzy)

print("
Métricas ML Tendencia:")
for k, v in vol_results['metrics'].items():
    if 'r2' in k:
        print(f" - {k.upper()}: {v:.4f}")
    else:
        print(f" - {k.upper()}: ${v:,.2f}")

df_scored = assign_commercial_tiers(df_fuzzy, prop_results, vol_results)
display(df_scored[['numero_id', 'score_propension_difuso', 'prob_adopcion', 'volumen_base_12m', 'delta_ml_tendencia', 'volumen_proyectado_12m', 'tier_comercial']].head())



# ## 🎯 6. Capa 4: Optimización Matemática (Binary Knapsack Optimization)
# 
# Maximización del retorno de captación bajo restricciones de presupuesto $B = \$50,000,000$ COP y capacidad $K = 15,000$ clientes.
# 
# 

# In[ ]:


opt_results = optimize_campaign_launch(
    df_scored,
    budget_B=50_000_000,
    max_capacity_K=15_000,
    cost_per_client_C=15_000,
    use_fuzzy=True
)

df_final = opt_results['df_opt']

print("
--- RESULTADOS DE OPTIMIZACIÓN ---")
print(f" - Clientes Seleccionados: {opt_results['selected_count']:,}")
print(f" - Presupuesto Utilizado: ${opt_results['total_cost']:,.0f} / ${opt_results['budget_B']:,.0f}")
print(f" - Captación Esperada Total: ${opt_results['total_expected_return']:,.0f}")
print(f" - ROI Esperado: {opt_results['roi']:.2f}x")



# ## ⚙️ 7. Modelo Conceptual & Diagrama de Procesos CREAN
# 
# Diagrama formal de procesos en sintaxis Mermaid que evidencia el flujo de información, los actores involucrados y los puntos de decisión soportando los 7 procesos de CREAN:
# 
# 

# In[ ]:


# Diagrama Mermaid de Procesos CREAN
mermaid_diagram = get_crean_mermaid_diagram()
print(mermaid_diagram)

# Mapeo a los 7 Procesos CREAN
df_procesos = pd.DataFrame(map_crean_processes())
display(df_procesos)



# ## 📌 8. Conclusiones para la Sustentación Ejecutiva (20 Minutos)
# 
# 1. **Rigor Cuantitativo e Interpretabilidad**: La solución combina la caja blanca (Lógica Difusa) con el poder predictivo del ML ensemble sin data leakage.
# 2. **Optimización con Restricciones Reales**: Asignación eficiente del presupuesto de campaña maximizando el retorno esperado bajo límites operativos de onboarding.
# 3. **Integración Transparente**: Alineación 100% con los 7 procesos operativos de CREAN y soporte MLOps mediante monitoreo continuo de Data Drift (PSI).
# 
# 
