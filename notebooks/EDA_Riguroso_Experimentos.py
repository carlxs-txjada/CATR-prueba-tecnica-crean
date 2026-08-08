#!/usr/bin/env python
# coding: utf-8

# # EDA Riguroso y Experimentos Avanzados
# 
# Este notebook contiene el Análisis Exploratorio de Datos (EDA) detallado y la Prueba de Concepto (PoC) para modelos experimentales como el Hurdle Model y Target Encoding.

# In[ ]:


import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import r2_score, mean_absolute_error, roc_auc_score, average_precision_score

PROJECT_ROOT = os.path.abspath(os.getcwd())
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_engineering.pipeline import build_consolidated_dataset

plt.style.use('seaborn-v0_8-whitegrid')
df = build_consolidated_dataset()
print(f"Dataset shape: {df.shape}")

# ## 1. Análisis de Distribuciones (Colas Pesadas)

# In[ ]:


fig, axes = plt.subplots(1, 2, figsize=(15, 5))

sns.histplot(df[df['inversion_sin_invesbot'] > 0]['inversion_sin_invesbot'], bins=50, log_scale=True, ax=axes[0], color='blue')
axes[0].set_title('Distribución Logarítica de Inversión (>0)')
axes[0].set_xlabel('Inversión (Escala Log)')

sns.histplot(df[df['liquidez_total'] > 0]['liquidez_total'], bins=50, log_scale=True, ax=axes[1], color='green')
axes[1].set_title('Distribución Logarítica de Liquidez (>0)')
axes[1].set_xlabel('Liquidez Total (Escala Log)')

plt.tight_layout()
plt.show()

# ## 2. Hurdle Model (Prueba de Concepto para Volumen)

# In[ ]:


# Etapa 1: Clasificador (Delta > 0)
df['delta_positivo'] = (df['target_delta_inversion'] > 0).astype(int)
print(f"Proporción con delta positivo: {df['delta_positivo'].mean():.4%}")

features_tendencia = ['ingresos_mensuales', 'total_egresos_mensuales', 'total_activos', 'total_pasivos', 'estimador_ingreso', 'aho_saldo_actual', 'aho_saldo_prom_12m', 'aho_slope', 'aho_delta', 'bols_saldo_actual', 'bols_saldo_prom_12m', 'bols_slope', 'bols_delta', 'capacidad_ahorro', 'ratio_endeudamiento', 'liquidez_total', 'patrimonio_neto', 'diferencia_ingreso_estimado', 'tendencia_liquidez', 'delta_liquidez', 'num_productos_activos', 'ratio_liquidez_egresos', 'ratio_deuda_ingresos', 'volatilidad_global', 'flag_alta_liquidez']

X = df[features_tendencia]
y_class = df['delta_positivo']
y_reg = np.log1p(df[df['delta_positivo'] == 1]['target_delta_inversion'])
X_reg = X.loc[df['delta_positivo'] == 1]

# Entrenar Clasificador
clf = LGBMClassifier(n_estimators=100, is_unbalance=True, random_state=42, verbose=-1)
X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.2, stratify=y_class, random_state=42)
clf.fit(X_train_c, y_train_c)
auc_c = roc_auc_score(y_test_c, clf.predict_proba(X_test_c)[:, 1])
print(f"Etapa 1 - Clasificador AUC: {auc_c:.4f}")

# Entrenar Regresor
reg = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)
reg.fit(X_train_r, y_train_r)
r2_r = r2_score(y_test_r, reg.predict(X_test_r))
print(f"Etapa 2 - Regresor (Log scale) R2: {r2_r:.4f}")

if r2_r > 0:
    print("El Hurdle Model demostró ser efectivo para superar R2 <= 0. Se procederá a implementarlo en trainer.py")
else:
    print("Hurdle Model sigue con R2 negativo, la predicción determinística V_base es la mejor opción.")
