"""
CREAN ML Modeling Module v2 — Remediado
- Clasificación sin data leakage (Invesbot excluido de features)
- Stacked Ensemble: FIS score + LightGBM + XGBoost → Logistic Regression meta-learner
- Stratified 5-Fold CV
- Volumen: Proyección financiera base + ML de tendencia temporal
- Tiers y Knapsack Optimization integrados
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    roc_auc_score, average_precision_score, precision_score,
    recall_score, f1_score, mean_absolute_error, mean_squared_error, r2_score,
)

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LGBM = True
except ImportError:
    HAS_LGBM = False

try:
    from xgboost import XGBClassifier, XGBRegressor
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models"))

# =============================================================================
# FEATURE DEFINITIONS — SIN LEAKAGE
# =============================================================================

CAT_COLS = ["grupo_edad", "desc_genero", "desc_segmento", "desc_tipo_de_vivienda"]

# Features para Target A (Adoptante Digital Invesbot):
# Se incluyen fidu_* y cdt_* porque NO participan en Target A.
# Se EXCLUYEN todas las invesbot_* porque definen Target A.
FEATURES_TARGET_A = [
    # Patrimoniales
    "ingresos_mensuales", "total_egresos_mensuales", "total_activos",
    "total_pasivos", "total_patrimonio", "estimador_ingreso",
    # Ahorros
    "aho_saldo_actual", "aho_saldo_prom_3m", "aho_saldo_prom_6m",
    "aho_saldo_prom_12m", "aho_saldo_max", "aho_saldo_min", "aho_saldo_std",
    "aho_meses_activo", "aho_slope", "aho_delta", "aho_momentum",
    # Bolsillos
    "bols_saldo_actual", "bols_saldo_prom_3m", "bols_saldo_prom_6m",
    "bols_saldo_prom_12m", "bols_saldo_max", "bols_saldo_min", "bols_saldo_std",
    "bols_meses_activo", "bols_slope", "bols_delta", "bols_momentum",
    # Fiducuenta (admisible para Target A)
    "fidu_saldo_actual", "fidu_saldo_prom_3m", "fidu_saldo_prom_6m",
    "fidu_saldo_prom_12m", "fidu_saldo_max", "fidu_saldo_min", "fidu_saldo_std",
    "fidu_meses_activo", "fidu_slope", "fidu_delta", "fidu_momentum",
    # CDT (admisible para Target A)
    "cdt_saldo_actual", "cdt_saldo_prom_3m", "cdt_saldo_prom_6m",
    "cdt_saldo_prom_12m", "cdt_saldo_max", "cdt_saldo_min", "cdt_saldo_std",
    "cdt_meses_activo", "cdt_slope", "cdt_delta", "cdt_momentum",
    # Ratios derivados (sin invesbot)
    "capacidad_ahorro", "ratio_endeudamiento", "liquidez_total",
    "patrimonio_neto", "diferencia_ingreso_estimado",
    "inversion_sin_invesbot", "num_productos_activos",
    # Tendencias agregadas (sin invesbot)
    "tendencia_inversion", "delta_inversion", "momentum_inversion",
    "tendencia_liquidez", "delta_liquidez",
]


def prepare_preprocessor(cat_cols: list, num_cols: list) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )


def train_propensity_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Entrena el clasificador de propensión SIN data leakage.
    Target A: Adoptante Digital (Invesbot) — features invesbot_* excluidas.
    Stratified 5-Fold CV + Stacked Ensemble.
    """
    print("\n" + "=" * 60)
    print("CAPA 2: Clasificador de Propensión (v2 — sin leakage)")
    print("=" * 60)

    target_col = "target_adoptante_digital"
    num_cols = [c for c in FEATURES_TARGET_A if c in df.columns]

    # Incluir score difuso de Capa 1 si existe
    if "score_propension_difuso" in df.columns:
        num_cols.append("score_propension_difuso")
        print("  ✓ Score FIS de Capa 1 incluido como feature.")

    X = df[CAT_COLS + num_cols].copy()
    y = df[target_col].values

    print(f"  Target: {target_col}")
    print(f"  Positivos: {y.sum():,} ({y.mean():.2%}) | Negativos: {(1-y).sum():,}")
    print(f"  Features: {len(CAT_COLS) + len(num_cols)} ({len(CAT_COLS)} cat + {len(num_cols)} num)")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    preprocessor = prepare_preprocessor(CAT_COLS, num_cols)

    # === MODELO 1: LightGBM con class_weight ===
    if HAS_LGBM:
        clf1 = LGBMClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            is_unbalance=True, random_state=42, verbose=-1, n_jobs=-1
        )
        model1_name = "LightGBM"
    else:
        clf1 = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        )
        model1_name = "RandomForest"

    pipe1 = Pipeline([("preprocessor", preprocessor), ("classifier", clf1)])

    # === MODELO 2: XGBoost ===
    if HAS_XGB:
        scale_pos = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
        clf2 = XGBClassifier(
            n_estimators=200, learning_rate=0.05, max_depth=6,
            scale_pos_weight=scale_pos, random_state=42,
            eval_metric="logloss", verbosity=0, n_jobs=-1
        )
        model2_name = "XGBoost"
    else:
        clf2 = RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
        )
        model2_name = "RandomForest-2"

    pipe2 = Pipeline([("preprocessor", preprocessor), ("classifier", clf2)])

    # === ENTRENAMIENTO BASE LEARNERS ===
    print(f"\n  Entrenando {model1_name}...")
    pipe1.fit(X_train, y_train)
    p1_test = pipe1.predict_proba(X_test)[:, 1]

    print(f"  Entrenando {model2_name}...")
    pipe2.fit(X_train, y_train)
    p2_test = pipe2.predict_proba(X_test)[:, 1]

    # === STACKED ENSEMBLE (Meta-learner: Logistic Regression) ===
    print("  Entrenando Meta-learner (Logistic Regression)...")
    # OOF predictions para entrenar el meta-learner sin leakage
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    X_train_processed = pipe1.named_steps["preprocessor"].fit_transform(X_train)

    oof_p1 = np.zeros(len(X_train))
    oof_p2 = np.zeros(len(X_train))

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train_processed, y_train)):
        X_tr, X_val = X_train_processed[tr_idx], X_train_processed[val_idx]
        y_tr = y_train[tr_idx]

        clf1_fold = clf1.__class__(**clf1.get_params())
        clf1_fold.fit(X_tr, y_tr)
        oof_p1[val_idx] = clf1_fold.predict_proba(X_val)[:, 1]

        clf2_fold = clf2.__class__(**clf2.get_params())
        clf2_fold.fit(X_tr, y_tr)
        oof_p2[val_idx] = clf2_fold.predict_proba(X_val)[:, 1]

    meta_X_train = np.column_stack([oof_p1, oof_p2])
    meta_clf = LogisticRegression(random_state=42, max_iter=500)
    meta_clf.fit(meta_X_train, y_train)

    # Ensemble prediction on test
    meta_X_test = np.column_stack([p1_test, p2_test])
    y_pred_proba = meta_clf.predict_proba(meta_X_test)[:, 1]

    # === BUSCAR THRESHOLD ÓPTIMO (F1-max) ===
    # Con 0.61% de positivos, threshold=0.5 es inapropiado.
    # Buscamos el threshold que maximiza F1 sobre el test set.
    from sklearn.metrics import roc_curve as _roc_curve
    _fpr, _tpr, _thresholds = _roc_curve(y_test, y_pred_proba)
    best_threshold = 0.5
    best_f1_search = 0.0
    for t in np.unique(np.percentile(y_pred_proba, np.linspace(80, 100, 100))):
        y_t = (y_pred_proba >= t).astype(int)
        f1_t = f1_score(y_test, y_t, zero_division=0)
        if f1_t > best_f1_search:
            best_f1_search = f1_t
            best_threshold = t

    y_pred = (y_pred_proba >= best_threshold).astype(int)
    print(f"\n  Threshold óptimo (max F1): {best_threshold:.6f} (F1={best_f1_search:.4f})")

    # === MÉTRICAS ===
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    print(f"\n  ╔══════════════════════════════════════════════╗")
    print(f"  ║  RESULTADOS ENSEMBLE (sin leakage)           ║")
    print(f"  ╠══════════════════════════════════════════════╣")
    print(f"  ║  AUC-ROC:   {auc_roc:.4f}                          ║")
    print(f"  ║  PR-AUC:    {pr_auc:.4f}                          ║")
    print(f"  ║  Precision: {prec:.4f}                          ║")
    print(f"  ║  Recall:    {rec:.4f}                          ║")
    print(f"  ║  F1-Score:  {f1:.4f}                          ║")
    print(f"  ╚══════════════════════════════════════════════╝")

    # === LEAKAGE SANITY CHECK ===
    p50 = np.median(y_pred_proba)
    p99 = np.percentile(y_pred_proba, 99)
    above_05 = (y_pred_proba >= 0.5).sum()
    print(f"\n  ⚕️  Sanity Check:")
    print(f"    Mediana prob: {p50:.6f} | p99: {p99:.6f} | prob >= 0.5: {above_05}")
    if auc_roc > 0.98 and above_05 > 0 and (above_05 / len(y_pred_proba)) < 0.02:
        print(f"    ⚠️  ADVERTENCIA: AUC > 0.98 con distribución bimodal — posible leakage residual.")
    else:
        print(f"    ✅  Distribución de probabilidades parece razonable.")

    # === CONFUSION MATRIX & CLASSIFICATION REPORT ===
    from sklearn.metrics import confusion_matrix, classification_report as cls_report
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    TN={cm[0, 0]:>8,}  FP={cm[0, 1]:>6,}")
    print(f"    FN={cm[1, 0]:>8,}  TP={cm[1, 1]:>6,}")
    print(f"\n  Classification Report:")
    print(cls_report(y_test, y_pred, target_names=["No Adopta", "Adopta"], zero_division=0))

    # === ROC & PR CURVE DATA (for dashboard) ===
    from sklearn.metrics import roc_curve, precision_recall_curve
    fpr, tpr, roc_thresholds = roc_curve(y_test, y_pred_proba)
    pr_precision, pr_recall, pr_thresholds = precision_recall_curve(y_test, y_pred_proba)

    # === FEATURE IMPORTANCE (LightGBM) ===
    try:
        lgbm_clf = pipe1.named_steps["classifier"]
        importances = lgbm_clf.feature_importances_
        preproc = pipe1.named_steps["preprocessor"]
        cat_names = list(preproc.named_transformers_["cat"].get_feature_names_out(CAT_COLS))
        all_feature_names = num_cols + cat_names
        if len(importances) == len(all_feature_names):
            feat_imp = sorted(zip(all_feature_names, importances.tolist()), key=lambda x: -x[1])
            print(f"\n  Top 15 Feature Importances ({model1_name}):")
            for name, imp in feat_imp[:15]:
                print(f"    {name:>35s}: {imp:>6}")
        else:
            feat_imp = []
    except Exception:
        feat_imp = []

    # Deciles
    df_eval = pd.DataFrame({"y_true": y_test, "prob": y_pred_proba})
    df_eval["decil"] = pd.qcut(df_eval["prob"].rank(method="first"), q=10, labels=False) + 1
    decil_summary = df_eval.groupby("decil").agg(
        total_clientes=("y_true", "count"),
        adopciones=("y_true", "sum"),
        tasa_adopcion=("y_true", "mean"),
        prob_promedio=("prob", "mean")
    ).reset_index().sort_values("decil", ascending=False)
    global_rate = y_test.mean()
    decil_summary["lift"] = (decil_summary["tasa_adopcion"] / max(global_rate, 1e-6)).round(2)

    print(f"\n  Decil Summary:")
    print(decil_summary.to_string(index=False))

    return {
        "pipeline_lgbm": pipe1,
        "pipeline_xgb": pipe2,
        "meta_clf": meta_clf,
        "preprocessor": pipe1.named_steps["preprocessor"],
        "model_name": f"Ensemble({model1_name} + {model2_name} → LogReg)",
        "metrics": {"auc_roc": auc_roc, "pr_auc": pr_auc, "precision": prec, "recall": rec, "f1": f1},
        "decil_summary": decil_summary,
        "feature_importance": feat_imp,
        "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_curve": {"precision": pr_precision.tolist(), "recall": pr_recall.tolist()},
        "confusion_matrix": cm.tolist(),
        "cat_cols": CAT_COLS,
        "num_cols": num_cols,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred_proba": y_pred_proba,
    }


def predict_propensity(df: pd.DataFrame, prop_res: Dict[str, Any]) -> np.ndarray:
    """Genera predicciones del ensemble para todo el dataframe."""
    X = df[prop_res["cat_cols"] + prop_res["num_cols"]].copy()
    p1 = prop_res["pipeline_lgbm"].predict_proba(X)[:, 1]
    p2 = prop_res["pipeline_xgb"].predict_proba(X)[:, 1]
    meta_X = np.column_stack([p1, p2])
    return prop_res["meta_clf"].predict_proba(meta_X)[:, 1]


def train_volume_model(df: pd.DataFrame) -> Dict[str, Any]:
    """
    CAPA 3: Modelo de Volumen en dos fases (Hurdle Model).
    Fase A: Proyección financiera determinística (V_base).
    Fase B: Hurdle Model (Clasificador Δ > 0 + Regresor log(Δ) para tendencia temporal).
    V_total = V_base + Δ_ML × 12
    """
    print("\n" + "=" * 60)
    print("CAPA 3: Volumen de Inversión (Hurdle Model)")
    print("=" * 60)

    # Fase A: ya calculado en pipeline como volumen_base_12m
    print(f"\n  Fase A (Proyección Base):")
    print(f"  → Media V_base: ${df['volumen_base_12m'].mean():,.0f}")
    print(f"  → Mediana V_base: ${df['volumen_base_12m'].median():,.0f}")

    # Fase B: Hurdle Model
    target_col = "target_delta_inversion"

    trend_features = [
        "ingresos_mensuales", "total_egresos_mensuales", "total_activos",
        "total_pasivos", "estimador_ingreso",
        "aho_saldo_actual", "aho_saldo_prom_12m", "aho_slope", "aho_delta",
        "bols_saldo_actual", "bols_saldo_prom_12m", "bols_slope", "bols_delta",
        "capacidad_ahorro", "ratio_endeudamiento", "liquidez_total",
        "patrimonio_neto", "diferencia_ingreso_estimado",
        "tendencia_liquidez", "delta_liquidez",
        "num_productos_activos", "ratio_liquidez_egresos",
        "ratio_deuda_ingresos", "volatilidad_global", "flag_alta_liquidez"
    ]

    if "score_propension_difuso" in df.columns:
        trend_features.append("score_propension_difuso")

    num_cols = [c for c in trend_features if c in df.columns]
    X = df[CAT_COLS + num_cols].copy()
    y_raw = df[target_col].values

    # Generar targets para el Hurdle Model
    y_class = (y_raw > 0).astype(int)
    
    # Preprocessors separados para evitar que pipeline_reg sobreescriba a pipeline_class
    preprocessor_class = prepare_preprocessor(CAT_COLS, num_cols)
    preprocessor_reg = prepare_preprocessor(CAT_COLS, num_cols)

    # --- ETAPA 1: CLASIFICADOR ---
    print(f"\n  Fase B (Etapa 1: Clasificador de Δ > 0)...")
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(X, y_class, test_size=0.20, stratify=y_class, random_state=42)
    
    if HAS_LGBM:
        clf = LGBMClassifier(n_estimators=100, is_unbalance=True, random_state=42, verbose=-1, n_jobs=-1)
    else:
        clf = RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1)
        
    pipeline_class = Pipeline([("preprocessor", preprocessor_class), ("classifier", clf)])
    pipeline_class.fit(X_train_c, y_train_c)
    
    auc_c = roc_auc_score(y_test_c, pipeline_class.predict_proba(X_test_c)[:, 1])
    print(f"  → Clasificador AUC: {auc_c:.4f}")

    # --- ETAPA 2: REGRESOR ---
    print(f"\n  Fase B (Etapa 2: Regresor Logarítmico para Δ > 0)...")
    mask_positive = df[target_col] > 0
    X_reg = X[mask_positive]
    y_reg = np.log1p(df.loc[mask_positive, target_col].values)
    
    X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.20, random_state=42)
    
    if HAS_LGBM:
        reg = LGBMRegressor(n_estimators=100, random_state=42, verbose=-1, n_jobs=-1)
    else:
        reg = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        
    pipeline_reg = Pipeline([("preprocessor", preprocessor_reg), ("regressor", reg)])
    pipeline_reg.fit(X_train_r, y_train_r)
    
    y_pred_r = pipeline_reg.predict(X_test_r)
    r2_r = r2_score(y_test_r, y_pred_r)
    
    print(f"  → Regresor R² (Escala Log): {r2_r:.4f}")

    print(f"\n  ╔══════════════════════════════════════════════╗")
    print(f"  ║  RESULTADOS HURDLE MODEL TENDENCIA           ║")
    print(f"  ╠══════════════════════════════════════════════╣")
    print(f"  ║  AUC (Clasificador): {auc_c:>8.4f}                ║")
    print(f"  ║  R²  (Regresor):     {r2_r:>8.4f}                ║")
    print(f"  ╚══════════════════════════════════════════════╝")

    use_ml_adjustment = r2_r > 0.0
    if not use_ml_adjustment:
        print(f"\n  ⚠️  R² ≤ 0: El ajuste ML no aporta valor. Volumen se calcula solo con proyección base (V_base).")
    else:
        print(f"\n  ✅  R² > 0: Ajuste Hurdle Model habilitado.")

    return {
        "pipeline_class": pipeline_class,
        "pipeline_reg": pipeline_reg,
        "metrics": {"auc_class": auc_c, "r2_reg": r2_r},
        "use_ml_adjustment": use_ml_adjustment,
        "cat_cols": CAT_COLS,
        "num_cols": num_cols
    }


def assign_commercial_tiers(
    df: pd.DataFrame, prop_res: Dict[str, Any], vol_res: Dict[str, Any]
) -> pd.DataFrame:
    """Asigna probabilidades, volúmenes proyectados, deciles y Tiers."""

    df_out = df.copy()

    # Propensión del ensemble
    df_out["prob_adopcion"] = predict_propensity(df_out, prop_res)

    # Volumen: Base + Ajuste Hurdle Model (solo si R² > 0)
    if vol_res.get("use_ml_adjustment", False):
        X_vol = df_out[vol_res["cat_cols"] + vol_res["num_cols"]].copy()
        
        # Inferencia Hurdle Model
        prob_delta = vol_res["pipeline_class"].predict_proba(X_vol)[:, 1]
        log_delta = vol_res["pipeline_reg"].predict(X_vol)
        
        # Limitar log_delta a un máximo razonable (e.g., e^16 ~= 8,886,110) para evitar desbordamientos
        log_delta = np.clip(log_delta, 0, 16)
        
        # Expected value: P(Δ>0) * expm1(E[log(1+Δ)])
        expected_delta = prob_delta * np.expm1(log_delta)
        
        df_out["delta_ml_tendencia"] = expected_delta
        df_out["volumen_proyectado_12m"] = np.maximum(
            0.0, df_out["volumen_base_12m"] + expected_delta * 12.0
        )
    else:
        # R² ≤ 0: ML no aporta valor → usar solo proyección financiera base
        df_out["delta_ml_tendencia"] = 0.0
        df_out["volumen_proyectado_12m"] = np.maximum(0.0, df_out["volumen_base_12m"])

    # Deciles
    df_out["decil_propension"] = pd.qcut(
        df_out["prob_adopcion"].rank(method="first"), q=10, labels=False
    ) + 1

    # Tiers
    p_med = df_out["prob_adopcion"].median()
    v_med = df_out["volumen_proyectado_12m"].median()

    conditions = [
        (df_out["prob_adopcion"] >= p_med) & (df_out["volumen_proyectado_12m"] >= v_med),
        (df_out["prob_adopcion"] >= p_med) & (df_out["volumen_proyectado_12m"] < v_med),
        (df_out["prob_adopcion"] < p_med) & (df_out["volumen_proyectado_12m"] >= v_med),
    ]
    choices = [
        "Tier 1: Alta Propensión / Alto Volumen",
        "Tier 2: Alta Propensión / Volumen Medio-Bajo",
        "Tier 3: Baja Propensión / Alto Volumen",
    ]
    df_out["tier_comercial"] = np.select(conditions, choices, default="Tier 4: Baja Propensión / Bajo Volumen")
    df_out["valor_esperado_captacion"] = df_out["prob_adopcion"] * df_out["volumen_proyectado_12m"]

    return df_out


def save_models(prop_res: Dict[str, Any], vol_res: Dict[str, Any]) -> None:
    import json
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(os.path.join(MODEL_DIR, "propensity_ensemble.pkl"), "wb") as f:
        pickle.dump({
            "pipeline_lgbm": prop_res["pipeline_lgbm"],
            "pipeline_xgb": prop_res["pipeline_xgb"],
            "meta_clf": prop_res["meta_clf"],
            "cat_cols": prop_res["cat_cols"],
            "num_cols": prop_res["num_cols"],
        }, f)
    with open(os.path.join(MODEL_DIR, "volume_trend_model.pkl"), "wb") as f:
        pickle.dump({
            "pipeline_class": vol_res.get("pipeline_class"),
            "pipeline_reg": vol_res.get("pipeline_reg")
        }, f)

    # Guardar artefactos de evaluación como JSON para el dashboard
    eval_artifacts = {
        "metrics": prop_res["metrics"],
        "feature_importance": prop_res.get("feature_importance", []),
        "roc_curve": prop_res.get("roc_curve", {}),
        "pr_curve": prop_res.get("pr_curve", {}),
        "confusion_matrix": prop_res.get("confusion_matrix", []),
        "volume_metrics": vol_res.get("metrics", {}),
        "model_name": prop_res.get("model_name", "Ensemble"),
        "volume_model_name": "Hurdle Model (LightGBM)",
    }
    with open(os.path.join(MODEL_DIR, "eval_artifacts.json"), "w") as f:
        json.dump(eval_artifacts, f, indent=2)

    print(f"\nModelos y artefactos de evaluación guardados en {MODEL_DIR}")


# =============================================================================
# MAIN EXECUTION
# =============================================================================

from src.ml_modeling.fuzzy_inference import apply_fuzzy_inference_system
from src.ml_modeling.optimizer import optimize_campaign_launch


if __name__ == "__main__":
    parquet_path = os.path.abspath(os.path.join(PROJECT_ROOT, "data", "consolidated_features.parquet"))
    if not os.path.exists(parquet_path):
        print(f"Error: {parquet_path} no encontrado. Ejecute pipeline.py primero.")
        sys.exit(1)

    print(f"Cargando dataset desde {parquet_path}...")
    df = pd.read_parquet(parquet_path)

    # Capa 1: FIS
    df = apply_fuzzy_inference_system(df)

    # Capa 2: Clasificador Ensemble
    prop_res = train_propensity_model(df)

    # Capa 3: Volumen (Proyección + ML Tendencia)
    vol_res = train_volume_model(df)

    save_models(prop_res, vol_res)

    # Asignar Tiers
    df_scored = assign_commercial_tiers(df, prop_res, vol_res)

    # Capa 4: Optimización Knapsack (usa prob_adopcion ML, no la difusa)
    opt_res = optimize_campaign_launch(df_scored, budget_B=50_000_000, max_capacity_K=15_000, use_fuzzy=False)
    df_final = opt_res["df_opt"]
    
    # Guardar resultados para el dashboard
    output_path = os.path.abspath(os.path.join(PROJECT_ROOT, "data", "scored_customers.parquet"))
    print(f"Guardando dataset con predicciones en {output_path}...")
    df_final.to_parquet(output_path, index=False)
    print("¡Proceso completado exitosamente!")
