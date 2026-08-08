import pandas as pd
from src.ml_modeling.fuzzy_inference import apply_fuzzy_inference_system
from src.ml_modeling.trainer import train_propensity_model, train_volume_model, assign_commercial_tiers

df = pd.read_parquet("data/consolidated_features.parquet")
df_fuzzy = apply_fuzzy_inference_system(df)
prop_results = train_propensity_model(df_fuzzy)
vol_results = train_volume_model(df_fuzzy)
df_scored = assign_commercial_tiers(df_fuzzy, prop_results, vol_results)

print("\n--- Estadísticas de Volumen Proyectado ---")
print(df_scored["volumen_proyectado_12m"].describe())
print("\n--- Estadísticas de Delta ML Tendencia ---")
print(df_scored["delta_ml_tendencia"].describe())
print("\n--- Top 10 mayores volumen_proyectado_12m ---")
print(df_scored.nlargest(10, "volumen_proyectado_12m")[["numero_id", "volumen_base_12m", "delta_ml_tendencia", "volumen_proyectado_12m"]])

df_scored.to_parquet("data/scored_customers.parquet", index=False)
