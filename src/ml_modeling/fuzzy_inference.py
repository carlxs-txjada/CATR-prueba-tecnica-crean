"""
CREAN Fuzzy Inference System (FIS)
Sistema de Inferencia Difusa (Mamdani/Sugeno) para el cálculo interpretable ("Caja Blanca")
de la Propensión de Adopción de la nueva App de Inversiones.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple


def trimf(x: float, a: float, b: float, c: float) -> float:
    """Función de membresía triangular difusa."""
    if x <= a or x >= c:
        return 0.0
    elif a < x <= b:
        return (x - a) / (b - a) if b > a else 1.0
    else:
        return (c - x) / (c - b) if c > b else 1.0


def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
    """Función de membresía trapezoidal difusa."""
    if x <= a or x >= d:
        return 0.0
    elif a <= x <= b:
        return (x - a) / (b - a) if b > a else 1.0
    elif b <= x <= c:
        return 1.0
    else:
        return (d - x) / (d - c) if d > c else 1.0


def compute_fuzzy_score_individual(liquidez: float, sof_digital: float, cap_ahorro: float) -> float:
    """
    Fuzzificación -> Reglas de Inferencia -> Desfuzzificación por Centro de Gravedad / Promedio Ponderado.
    
    Variables de Entrada:
    1. Liquidez ($): Ahorros + Bolsillos
       - Baja: trapmf(0, 0, 1M, 3M)
       - Media: trimf(2M, 6M, 12M)
       - Alta: trapmf(8M, 15M, 1e11, 1e11)
    2. Sofisticación Digital (Score 0-3): Invesbot + Inversión Virtual
       - Nula: trimf(-1, 0, 0.5)
       - Básica: trimf(0.5, 1, 1.5)
       - Avanzada: trapmf(1.5, 2, 5, 5)
    3. Capacidad de Ahorro ($): Ingresos - Egresos
       - Estrecha: trapmf(-1e9, -1e9, 0, 1M)
       - Holgada: trapmf(500k, 2M, 1e11, 1e11)
    """
    # 1. Fuzzificación
    l_baja = trapmf(liquidez, -1.0, -1.0, 1_000_000, 3_000_000)
    l_media = trimf(liquidez, 2_000_000, 6_000_000, 12_000_000)
    l_alta = trapmf(liquidez, 8_000_000, 15_000_000, 1e12, 1e12)

    d_nula = trapmf(sof_digital, -1.0, -1.0, 0.0, 0.4)
    d_basica = trimf(sof_digital, 0.3, 1.0, 1.7)
    d_avanzada = trapmf(sof_digital, 1.5, 2.0, 10.0, 10.0)

    c_estrecha = trapmf(cap_ahorro, -1e12, -1e12, 0.0, 1_000_000)
    c_holgada = trapmf(cap_ahorro, 500_000, 2_000_000, 1e12, 1e12)

    # 2. Reglas de Inferencia (Operador MIN para AND, MAX para agregación)
    # R1: SI Liquidez ALTA Y Sofisticación AVANZADA -> Propensión MUY ALTA (95)
    w1 = min(l_alta, d_avanzada)
    s1 = 95.0

    # R2: SI Liquidez ALTA Y Sofisticación BÁSICA -> Propensión ALTA (80)
    w2 = min(l_alta, d_basica)
    s2 = 80.0

    # R3: SI Capacidad HOLGADA Y Sofisticación AVANZADA -> Propensión MUY ALTA (90)
    w3 = min(c_holgada, d_avanzada)
    s3 = 90.0

    # R4: SI Liquidez MEDIA Y Capacidad HOLGADA -> Propensión MEDIA-ALTA (65)
    w4 = min(l_media, c_holgada)
    s4 = 65.0

    # R5: SI Liquidez MEDIA Y Sofisticación BÁSICA -> Propensión MEDIA (50)
    w5 = min(l_media, d_basica)
    s5 = 50.0

    # R6: SI Liquidez BAJA Y Sofisticación NULA -> Propensión BAJA (15)
    w6 = min(l_baja, d_nula)
    s6 = 15.0

    # R7: SI Capacidad ESTRECHA Y Liquidez BAJA -> Propensión MUY BAJA (10)
    w7 = min(c_estrecha, l_baja)
    s7 = 10.0

    # 3. Desfuzzificación (Promedio Ponderado / Sugeno Center of Gravity)
    weights = [w1, w2, w3, w4, w5, w6, w7]
    scores = [s1, s2, s3, s4, s5, s6, s7]
    
    total_w = sum(weights)
    if total_w < 1e-6:
        # Fallback a regla por defecto basada en liquidez continua normalizada
        return float(np.clip((liquidez / 15_000_000) * 100.0, 10.0, 90.0))

    fuzzy_score = sum(w * s for w, s in zip(weights, scores)) / total_w
    return float(np.clip(fuzzy_score, 0.0, 100.0))


def apply_fuzzy_inference_system(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aplica el Sistema de Inferencia Difusa a todo el dataframe de clientes.
    Genera la columna 'score_propension_difuso' (0-100) y 'prob_adopcion_difusa' (0-1).
    """
    print("\n--- Ejecutando Sistema de Inferencia Difusa (Mamdani/Sugeno FIS) ---")
    
    df_out = df.copy()
    
    # Calcular nivel de Sofisticación Digital (basado en tenencia de productos de inversión CDT y Fiducuenta, sin utilizar invesbot para evitar leakage)
    has_cdt = (df_out["cdt_saldo_actual"] > 0)
    has_fidu = (df_out["fidu_saldo_actual"] > 0)
    
    sof_digital = has_cdt.astype(float) * 1.5 + has_fidu.astype(float) * 1.5

    liquidez = df_out["liquidez_total"].values
    cap_ahorro = df_out["capacidad_ahorro"].values
    sof_arr = sof_digital.values

    scores = []
    for l, d, c in zip(liquidez, sof_arr, cap_ahorro):
        s = compute_fuzzy_score_individual(l, d, c)
        scores.append(s)

    df_out["score_propension_difuso"] = scores
    df_out["prob_adopcion_difusa"] = df_out["score_propension_difuso"] / 100.0

    print(f"Inferencia Difusa Completada. Score Promedio: {df_out['score_propension_difuso'].mean():.2f} / 100.")
    return df_out
