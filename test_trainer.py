import sys
import os
import pandas as pd
from src.data_engineering.pipeline import build_consolidated_dataset
from src.ml_modeling.fuzzy_inference import apply_fuzzy_inference_system
from src.ml_modeling.trainer import train_propensity_model, train_volume_model, assign_commercial_tiers
from src.ml_modeling.optimizer import optimize_campaign_launch

print("Cargando features...")
df = pd.read_parquet("data/consolidated_features.parquet")
print("Aplicando fuzzy inference...")
df_fuzzy = apply_fuzzy_inference_system(df)
print("Entrenando propension...")
prop_results = train_propensity_model(df_fuzzy)
print("Entrenando volumen...")
vol_results = train_volume_model(df_fuzzy)
print("Asignando tiers...")
df_scored = assign_commercial_tiers(df_fuzzy, prop_results, vol_results)
print("Optimizando campaña...")
opt_results = optimize_campaign_launch(df_scored)
print("¡Pipeline completo ejecutado exitosamente!")
