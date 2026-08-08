"""Análisis de viabilidad de targets ML sin data leakage"""
import pandas as pd
import numpy as np

df = pd.read_parquet('data/consolidated_features.parquet')

print('=== ANÁLISIS DE VIABILIDAD DE TARGETS ML ===')
print(f'Total clientes: {len(df):,}')
print(f'Target adopción (actual con leakage): {df["target_propension_adopcion"].mean():.4%} positivos ({df["target_propension_adopcion"].sum():,})')
print()

# Target LIMPIO: Solo Invesbot en el target, removido de features
has_invesbot = (df['invesbot_saldo_actual'] > 0) | (df['invesbot_meses_activo'] > 0)
print(f'Target puro Invesbot: {has_invesbot.mean():.4%} positivos ({has_invesbot.sum():,})')

# Target alternativo: Tiene producto de inversión (CDT o Fiducuenta)
has_inv_product = ((df['cdt_saldo_actual'] > 0) | (df['fidu_saldo_actual'] > 0)).astype(int)
print(f'Target tiene CDT|Fiducuenta: {has_inv_product.mean():.4%} positivos ({has_inv_product.sum():,})')

# Target compuesto limpio: Invesbot como target, sin invesbot en features
target_clean = has_invesbot.astype(int)

# Tendencia de saldos por producto
print('\n=== TENDENCIAS DE SALDO (señal temporal) ===')
for prefix, name in [('aho', 'Ahorros'), ('bols', 'Bolsillos'), ('fidu', 'Fiducuenta'), ('cdt', 'CDT')]:
    actual = df[f'{prefix}_saldo_actual']
    prom12 = df[f'{prefix}_saldo_prom_12m']
    delta = actual - prom12
    has_product = actual > 0
    n_with = has_product.sum()
    if n_with > 0:
        delta_holders = delta[has_product]
        print(f'{name}: {n_with:,} con producto | Delta(actual-prom12m) media=${delta_holders.mean():,.0f} | std=${delta_holders.std():,.0f}')

# Correlaciones con target limpio
features_clean = ['ingresos_mensuales', 'total_egresos_mensuales', 'total_activos', 'total_pasivos',
                  'estimador_ingreso', 'aho_saldo_actual', 'aho_saldo_prom_12m', 'aho_saldo_std',
                  'bols_saldo_actual', 'bols_saldo_prom_12m',
                  'fidu_saldo_actual', 'fidu_saldo_prom_12m',
                  'cdt_saldo_actual', 'cdt_saldo_prom_12m',
                  'capacidad_ahorro', 'ratio_endeudamiento', 'liquidez_total',
                  'patrimonio_neto', 'diferencia_ingreso_estimado', 'inversion_actual_total']

print('\n=== CORRELACIÓN CON TARGET PURO INVESBOT (features limpias) ===')
for f in features_clean:
    if f in df.columns:
        corr = df[f].corr(target_clean.astype(float))
        if abs(corr) > 0.02:
            print(f'  {f}: r={corr:.4f}')

# Variabilidad temporal: ¿hay suficiente varianza en las series para que un modelo temporal aprenda?
print('\n=== VARIABILIDAD TEMPORAL (std de saldos) ===')
for prefix, name in [('aho', 'Ahorros'), ('bols', 'Bolsillos'), ('fidu', 'Fiducuenta'), ('cdt', 'CDT')]:
    std_col = f'{prefix}_saldo_std'
    if std_col in df.columns:
        nonzero = df[df[std_col] > 0][std_col]
        print(f'{name}: {len(nonzero):,} clientes con variabilidad temporal | std media=${nonzero.mean():,.0f} | max=${nonzero.max():,.0f}')
