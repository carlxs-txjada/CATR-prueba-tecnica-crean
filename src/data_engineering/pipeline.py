"""
CREAN Data Engineering & Feature Extraction Pipeline (v2 — Remediado)
Ingesta SQLite, consolidación por numero_id, agregaciones RFM/temporales,
features de tendencia (slope/momentum/delta), ratios financieros y targets limpios sin leakage.
"""

import os
import sqlite3
import numpy as np
import pandas as pd
from typing import Tuple, Dict

DB_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "02_Datos"))
OUTPUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data"))


def get_db_connection(db_name: str) -> sqlite3.Connection:
    db_path = os.path.join(DB_DIR, db_name)
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    return sqlite3.connect(db_path)


def load_and_clean_clientes() -> pd.DataFrame:
    """Carga la base sociodemográfica y financiera estática de clientes."""
    conn = get_db_connection("clientes.db")
    df = pd.read_sql_query("SELECT * FROM clientes", conn)
    conn.close()

    df = df.drop_duplicates(subset=["numero_id"]).copy()

    cat_cols = ["grupo_edad", "desc_genero", "desc_segmento", "desc_tipo_de_vivienda"]
    for col in cat_cols:
        df[col] = df[col].fillna("DESCONOCIDO").astype(str).str.strip().str.upper()

    num_cols = [
        "ingresos_mensuales", "total_egresos_mensuales",
        "total_activos", "total_pasivos", "total_patrimonio",
    ]
    for col in num_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)

    return df


def load_estimador_ingresos() -> pd.DataFrame:
    """Carga la estimación de ingresos transaccionales."""
    conn = get_db_connection("estimador_ing.db")
    df = pd.read_sql_query("SELECT numero_id, estimador_ingreso FROM estimador_ing", conn)
    conn.close()

    df = df.groupby("numero_id", as_index=False)["estimador_ingreso"].max()
    df["estimador_ingreso"] = pd.to_numeric(df["estimador_ingreso"], errors="coerce").fillna(0.0)
    return df


def aggregate_transactional_db(db_name: str, table_name: str, prefix: str) -> pd.DataFrame:
    """
    Agrupa series de tiempo por cliente. Calcula estadísticos de saldo Y features de tendencia.
    v2: Agrega slope (regresión lineal temporal), delta (actual - prom_6m), momentum (prom_3m - prom_6m).
    """
    conn = get_db_connection(db_name)
    query = f"SELECT fecha, numero_id, saldo FROM {table_name} ORDER BY numero_id, fecha"
    df = pd.read_sql_query(query, conn)
    conn.close()

    if df.empty:
        return pd.DataFrame(columns=["numero_id"])

    df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")
    df["saldo"] = pd.to_numeric(df["saldo"], errors="coerce").fillna(0.0)

    max_date = df["fecha"].max()
    d3m = max_date - pd.DateOffset(months=3)
    d6m = max_date - pd.DateOffset(months=6)

    # Métricas globales por cliente
    agg_global = df.groupby("numero_id").agg(
        saldo_actual=("saldo", "last"),
        saldo_prom_12m=("saldo", "mean"),
        saldo_max=("saldo", "max"),
        saldo_min=("saldo", "min"),
        saldo_std=("saldo", "std"),
        meses_activo=("fecha", lambda x: x.dt.to_period("M").nunique())
    ).reset_index()

    # Promedios 3m y 6m
    df_3m = df[df["fecha"] >= d3m].groupby("numero_id")["saldo"].mean().rename(f"{prefix}_saldo_prom_3m")
    df_6m = df[df["fecha"] >= d6m].groupby("numero_id")["saldo"].mean().rename(f"{prefix}_saldo_prom_6m")

    # Slope (tendencia lineal temporal por cliente)
    def compute_slope(group):
        if len(group) < 3:
            return 0.0
        x = np.arange(len(group), dtype=float)
        y = group["saldo"].values.astype(float)
        try:
            slope = np.polyfit(x, y, 1)[0]
        except (np.linalg.LinAlgError, ValueError):
            slope = 0.0
        return slope

    slopes = df.groupby("numero_id").apply(compute_slope, include_groups=False).rename(f"{prefix}_slope")

    res = agg_global.merge(df_3m, on="numero_id", how="left")
    res = res.merge(df_6m, on="numero_id", how="left")
    res = res.merge(slopes, on="numero_id", how="left")

    # Renombrar con prefijo
    rename_dict = {
        "saldo_actual": f"{prefix}_saldo_actual",
        "saldo_prom_12m": f"{prefix}_saldo_prom_12m",
        "saldo_max": f"{prefix}_saldo_max",
        "saldo_min": f"{prefix}_saldo_min",
        "saldo_std": f"{prefix}_saldo_std",
        "meses_activo": f"{prefix}_meses_activo",
    }
    res = res.rename(columns=rename_dict)
    res = res.fillna(0.0)

    # Delta (actual - prom_6m) y Momentum (prom_3m - prom_6m)
    res[f"{prefix}_delta"] = res[f"{prefix}_saldo_actual"] - res[f"{prefix}_saldo_prom_6m"]
    res[f"{prefix}_momentum"] = res[f"{prefix}_saldo_prom_3m"] - res[f"{prefix}_saldo_prom_6m"]

    return res


def build_consolidated_dataset() -> pd.DataFrame:
    """
    Ejecuta la ingesta completa y consolidación por numero_id.
    v2: Incluye targets limpios sin leakage y features de tendencia.
    """
    print("=" * 60)
    print("CREAN Data Pipeline v2 — Remediado (sin leakage)")
    print("=" * 60)

    print("\n[1/7] Cargando base de clientes...")
    df_main = load_and_clean_clientes()
    print(f"  → {len(df_main):,} clientes únicos.")

    print("[2/7] Cargando estimador de ingresos...")
    df_est = load_estimador_ingresos()
    df_main = df_main.merge(df_est, on="numero_id", how="left")
    df_main["estimador_ingreso"] = df_main["estimador_ingreso"].fillna(0.0)

    prod_configs = [
        ("crean_aho_cte.db", "crean_aho_cte", "aho"),
        ("crean_bolsillos.db", "crean_bolsillos", "bols"),
        ("crean_fiducuenta.db", "crean_fiducuenta", "fidu"),
        ("crean_inv_virtual_cdt.db", "crean_inv_virtual_cdt", "cdt"),
        ("invesbot.db", "invesbot", "invesbot"),
    ]

    for i, (db_name, tbl_name, prefix) in enumerate(prod_configs, start=3):
        print(f"[{i}/7] Procesando {db_name} (con features de tendencia)...")
        df_prod = aggregate_transactional_db(db_name, tbl_name, prefix)
        df_main = df_main.merge(df_prod, on="numero_id", how="left")
        prod_cols = [c for c in df_main.columns if c.startswith(f"{prefix}_")]
        df_main[prod_cols] = df_main[prod_cols].fillna(0.0)

    # === RATIOS FINANCIEROS DERIVADOS ===
    print("\nCalculando ratios financieros...")
    df_main["capacidad_ahorro"] = df_main["ingresos_mensuales"] - df_main["total_egresos_mensuales"]
    df_main["ratio_endeudamiento"] = (
        df_main["total_pasivos"] / np.maximum(df_main["total_activos"], 1.0)
    ).clip(0.0, 5.0)
    df_main["liquidez_total"] = df_main["aho_saldo_actual"] + df_main["bols_saldo_actual"]
    df_main["patrimonio_neto"] = df_main["total_activos"] - df_main["total_pasivos"]
    df_main["diferencia_ingreso_estimado"] = df_main["estimador_ingreso"] - df_main["ingresos_mensuales"]

    # Inversión actual SIN Invesbot (para features limpias)
    df_main["inversion_sin_invesbot"] = df_main["fidu_saldo_actual"] + df_main["cdt_saldo_actual"]
    # Inversión actual CON Invesbot (solo para referencia, NO usar como feature del clasificador)
    df_main["inversion_actual_total"] = df_main["inversion_sin_invesbot"] + df_main["invesbot_saldo_actual"]

    # Nuevos Ratios Financieros Avanzados
    df_main["ratio_liquidez_egresos"] = df_main["liquidez_total"] / np.maximum(df_main["total_egresos_mensuales"], 1.0)
    df_main["ratio_deuda_ingresos"] = df_main["total_pasivos"] / np.maximum(df_main["ingresos_mensuales"], 1.0)
    df_main["ratio_inversion_patrimonio"] = df_main["inversion_sin_invesbot"] / np.maximum(df_main["total_patrimonio"], 1.0)

    # Tendencia agregada de inversión (sin Invesbot)
    df_main["tendencia_inversion"] = df_main["fidu_slope"] + df_main["cdt_slope"]
    df_main["delta_inversion"] = df_main["fidu_delta"] + df_main["cdt_delta"]
    df_main["momentum_inversion"] = df_main["fidu_momentum"] + df_main["cdt_momentum"]

    # Tendencia agregada de liquidez
    df_main["tendencia_liquidez"] = df_main["aho_slope"] + df_main["bols_slope"]
    df_main["delta_liquidez"] = df_main["aho_delta"] + df_main["bols_delta"]

    # Agregaciones de Volatilidad
    df_main["volatilidad_global"] = (
        df_main["aho_saldo_std"] + df_main["bols_saldo_std"] + 
        df_main["fidu_saldo_std"] + df_main["cdt_saldo_std"]
    )

    # Número total de productos financieros activos (SIN invesbot para evitar leakage con target_adoptante_digital)
    df_main["num_productos_activos"] = (
        (df_main["aho_saldo_actual"] > 0).astype(int) +
        (df_main["bols_saldo_actual"] > 0).astype(int) +
        (df_main["fidu_saldo_actual"] > 0).astype(int) +
        (df_main["cdt_saldo_actual"] > 0).astype(int)
        # invesbot_saldo_actual EXCLUIDO: participa en la definición de target_adoptante_digital
    )

    # Variables de Comportamiento (Flags)
    umbral_liquidez = 8_000_000
    df_main["flag_alta_liquidez"] = (df_main["liquidez_total"] > umbral_liquidez).astype(int)
    df_main["flag_inversor_activo"] = ((df_main["tendencia_inversion"] > 0) | (df_main["delta_inversion"] > 0)).astype(int)


    # === TARGETS LIMPIOS (SIN LEAKAGE) ===
    print("\nDefiniendo targets limpios...")

    # Target A: Adoptante Digital Puro (Invesbot)
    # Nota: Las features invesbot_* se EXCLUYEN del vector X del clasificador
    df_main["target_adoptante_digital"] = (
        (df_main["invesbot_saldo_actual"] > 0) | (df_main["invesbot_meses_activo"] > 0)
    ).astype(int)

    # Target B: Inversor Sofisticado (CDT | Fiducuenta)
    # Las features fidu_* y cdt_* se EXCLUYEN del vector X cuando se usa este target
    df_main["target_inversor_sofisticado"] = (
        (df_main["cdt_saldo_actual"] > 0) | (df_main["fidu_saldo_actual"] > 0)
    ).astype(int)

    # Volumen base: Proyección financiera determinística (CAPA 3A)
    alpha = 0.20
    # Limitar capacidad_ahorro para proyección financiera base para evitar outliers gigantes
    capacidad_ahorro_limitada = np.clip(df_main["capacidad_ahorro"], 0.0, 100_000_000.0)
    df_main["volumen_base_12m"] = (
        df_main["inversion_sin_invesbot"] +
        capacidad_ahorro_limitada * 12.0 * alpha
    )

    # Target de tendencia para ML de regresión (CAPA 3B)
    # Delta de saldo de inversión (actual vs prom_6m) — variable independiente de features transversales
    df_main["target_delta_inversion"] = df_main["delta_inversion"]

    t_a = df_main["target_adoptante_digital"].sum()
    t_b = df_main["target_inversor_sofisticado"].sum()
    print(f"  → Target A (Adoptante Digital Invesbot): {t_a:,} positivos ({t_a/len(df_main):.2%})")
    print(f"  → Target B (Inversor Sofisticado CDT|Fidu): {t_b:,} positivos ({t_b/len(df_main):.2%})")

    print(f"\nConsolidación finalizada: {len(df_main):,} filas × {len(df_main.columns)} columnas.")
    return df_main


def save_processed_data(df: pd.DataFrame, file_name: str = "consolidated_features.parquet") -> str:
    """Guarda el dataset procesado."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    file_path = os.path.join(OUTPUT_DIR, file_name)
    if file_name.endswith(".parquet"):
        df.to_parquet(file_path, index=False)
    else:
        df.to_csv(file_path, index=False)
    print(f"Dataset guardado en: {file_path}")
    return file_path


if __name__ == "__main__":
    df_features = build_consolidated_dataset()
    save_processed_data(df_features, "consolidated_features.parquet")
