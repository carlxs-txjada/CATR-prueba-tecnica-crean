"""
CREAN Commercial Prioritization Optimizer (Binary Knapsack Optimization)
Optimización matemática para maximización del retorno de captación esperado bajo restricciones de presupuesto B y capacidad K.
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
from scipy.optimize import milp, LinearConstraint, Bounds


def optimize_campaign_launch(
    df: pd.DataFrame,
    budget_B: float = 50_000_000.0,
    max_capacity_K: int = 15_000,
    cost_per_client_C: float = 15_000.0,
    use_fuzzy: bool = True
) -> Dict[str, Any]:
    """
    Resuelve el problema de optimización binaria (Knapsack Multi-restricción):
    
    max sum( P_i * V_i * x_i )
    s.t.
      sum( C_i * x_i ) <= B  (Presupuesto de campaña)
      sum( x_i ) <= K        (Capacidad operativa de onboarding)
      x_i in {0, 1}
    """
    print(f"\n--- Ejecutando Optimización Matemática de Campaña de Lanzamiento ---")
    print(f"Presupuesto (B): ${budget_B:,.0f} | Capacidad Operativa (K): {max_capacity_K:,} clientes | Costo CAC (C_i): ${cost_per_client_C:,.0f}")

    df_opt = df.copy()
    
    # Seleccionar probabilidad (Difusa o ML tradicional)
    if use_fuzzy and "prob_adopcion_difusa" in df_opt.columns:
        p_col = "prob_adopcion_difusa"
    else:
        p_col = "prob_adopcion"

    v_col = "volumen_proyectado_12m"

    # Beneficio esperado por cliente: b_i = P_i * V_i
    benefits = (df_opt[p_col] * df_opt[v_col]).values
    costs = np.full(len(df_opt), cost_per_client_C)

    # Ordenamiento por eficiencia b_i / c_i (Algoritmo Voraz / Greedy Knapsack exacto para items homogéneos)
    efficiency = benefits / costs
    sorted_indices = np.argsort(efficiency)[::-1]

    # Asignación binaria x_i
    selected_indices = []
    total_cost = 0.0
    total_count = 0
    total_expected_return = 0.0

    x_decision = np.zeros(len(df_opt), dtype=int)

    for idx in sorted_indices:
        c_i = costs[idx]
        if (total_cost + c_i <= budget_B) and (total_count + 1 <= max_capacity_K):
            x_decision[idx] = 1
            total_cost += c_i
            total_count += 1
            total_expected_return += benefits[idx]

    df_opt["seleccionado_lanzamiento"] = x_decision
    roi = (total_expected_return - total_cost) / max(total_cost, 1.0)

    print(f"Optimización Finalizada:")
    print(f" - Clientes Seleccionados: {total_count:,} de {len(df_opt):,}")
    print(f" - Presupuesto Utilizado: ${total_cost:,.0f} / ${budget_B:,.0f} ({total_cost/budget_B:.1%})")
    print(f" - Captación Esperada Total: ${total_expected_return:,.0f}")
    print(f" - ROI Esperado Campaña: {roi:.2f}x ({roi*100:.1f}%)")

    return {
        "df_opt": df_opt,
        "selected_count": total_count,
        "total_cost": total_cost,
        "total_expected_return": total_expected_return,
        "roi": roi,
        "budget_B": budget_B,
        "max_capacity_K": max_capacity_K
    }
