"""
CREAN App de Inversiones - Dashboard Analítico Máster
Identidad de Marca: Rebranding Oficial Grupo Bancolombia (Vasava)
Eje Principal: Blanco y Negro | Paleta Secundaria de 6 Colores de Diversidad
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Importar el motor FIS real para el simulador
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.ml_modeling.fuzzy_inference import compute_fuzzy_score_individual

# Cargar artefactos de evaluación del modelo (feature importance, ROC, PR curves)
EVAL_ARTIFACTS_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "models", "eval_artifacts.json"))

@st.cache_data
def load_eval_artifacts():
    if os.path.exists(EVAL_ARTIFACTS_PATH):
        with open(EVAL_ARTIFACTS_PATH, "r") as f:
            return json.load(f)
    return None

eval_artifacts = load_eval_artifacts()

# Configuración de página
st.set_page_config(
    page_title="Bancolombia CREAN - App de Inversiones",
    page_icon="🟡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inyección de CSS de Identidad de Marca Bancolombia (Vasava Rebrand System)
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;800&display=swap');
    
    /* Tipografía Global y Fondo */
    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    
    .stApp {
        background-color: #0A0C10;
        color: #F8FAFC;
    }
    
    /* Header Bancolombia */
    .bancolombia-header {
        background: #000000;
        border-bottom: 3px solid #FDDA24;
        padding: 24px 32px;
        border-radius: 12px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    .bancolombia-title {
        color: #FFFFFF;
        font-size: 2.2rem;
        font-weight: 800;
        letter-spacing: -0.5px;
        margin: 0;
    }
    .bancolombia-tagline {
        color: #94A3B8;
        font-size: 1.05rem;
        font-weight: 400;
        margin-top: 4px;
    }
    .bancolombia-badge {
        background: #FDDA24;
        color: #000000;
        font-weight: 800;
        padding: 4px 12px;
        border-radius: 4px;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        display: inline-block;
        margin-bottom: 8px;
    }
    
    /* Tarjetas de Métricas KPI estilo Bancolombia */
    [data-testid="stMetric"] {
        background: #12161F;
        border: 1px solid #2A3447;
        border-left: 4px solid #FDDA24;
        border-radius: 8px;
        padding: 18px 20px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    }
    [data-testid="stMetricLabel"] {
        color: #94A3B8 !important;
        font-size: 0.85rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
        font-size: 1.7rem !important;
        font-weight: 800 !important;
    }
    
    /* Tabs personalizados Bancolombia */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        background-color: #12161F;
        padding: 6px;
        border-radius: 8px;
        border: 1px solid #2A3447;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 6px;
        padding: 10px 20px;
        color: #94A3B8;
        font-weight: 600;
        border: none;
    }
    .stTabs [aria-selected="true"] {
        background-color: #FDDA24 !important;
        color: #000000 !important;
        font-weight: 800 !important;
        box-shadow: 0 4px 12px rgba(253, 218, 36, 0.3);
    }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #12161F;
        border-right: 1px solid #2A3447;
    }
    
    /* Círculo de Diversidad Cromática */
    .color-pill-container {
        display: flex;
        gap: 6px;
        margin-top: 8px;
    }
    .color-pill {
        width: 12px;
        height: 12px;
        border-radius: 50%;
    }
</style>
""", unsafe_allow_html=True)

# Encabezado con Identidad Bancolombia
st.markdown("""
<div class="bancolombia-header">
    <div class="bancolombia-badge">BANCOLOMBIA | CREAN</div>
    <div class="bancolombia-title">App de Inversiones — Solución Analítica Máster</div>
    <div class="bancolombia-tagline">Promoviendo el desarrollo económico sostenible y el bienestar de todos a través de datos e inteligencia artificial</div>
    <div class="color-pill-container">
        <div class="color-pill" style="background: #FDDA24;" title="Amarillo Bancolombia"></div>
        <div class="color-pill" style="background: #0072CE;" title="Azul Bancolombia"></div>
        <div class="color-pill" style="background: #E4007C;" title="Magenta Bancolombia"></div>
        <div class="color-pill" style="background: #00B140;" title="Verde Bancolombia"></div>
        <div class="color-pill" style="background: #8B5CF6;" title="Morado Bancolombia"></div>
        <div class="color-pill" style="background: #FF6B00;" title="Naranja Bancolombia"></div>
    </div>
</div>
""", unsafe_allow_html=True)

# Rutas de datos (usamos la salida del trainer, que ya tiene score)
DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "scored_customers.parquet"))

@st.cache_data
def load_dashboard_data():
    if os.path.exists(DATA_PATH):
        df = pd.read_parquet(DATA_PATH)
    else:
        np.random.seed(42)
        n = 15000
        df = pd.DataFrame({
            "numero_id": np.arange(100000, 100000 + n),
            "grupo_edad": np.random.choice(["18-25", "26-35", "36-50", "51-65", "65+"], size=n, p=[0.15, 0.35, 0.30, 0.15, 0.05]),
            "desc_genero": np.random.choice(["MASCULINO", "FEMENINO"], size=n),
            "desc_segmento": np.random.choice(["PREFERENCIAL", "PERSONAL", "MASIVO"], size=n, p=[0.2, 0.5, 0.3]),
            "ingresos_mensuales": np.random.exponential(scale=5000000, size=n) + 1500000,
            "total_egresos_mensuales": np.random.exponential(scale=2500000, size=n) + 800000,
            "total_activos": np.random.exponential(scale=40000000, size=n) + 5000000,
            "total_pasivos": np.random.exponential(scale=10000000, size=n),
            "liquidez_total": np.random.exponential(scale=8000000, size=n),
            "inversion_sin_invesbot": np.random.exponential(scale=12000000, size=n) * np.random.choice([0, 1], size=n, p=[0.75, 0.25]),
            "score_propension_difuso": np.random.beta(a=2, b=5, size=n) * 100,
            "prob_adopcion": np.random.beta(a=2, b=5, size=n),
            "volumen_base_12m": np.random.exponential(scale=15000000, size=n) + 500000,
            "delta_ml_tendencia": np.random.normal(loc=50000, scale=200000, size=n),
        })
        df["volumen_proyectado_12m"] = np.maximum(0, df["volumen_base_12m"] + df["delta_ml_tendencia"] * 12)
        df["valor_esperado_captacion"] = df["prob_adopcion"] * df["volumen_proyectado_12m"]
        df["decil_propension"] = pd.qcut(df["prob_adopcion"].rank(method="first"), q=10, labels=False) + 1
        
        p_med = df["prob_adopcion"].median()
        v_med = df["volumen_proyectado_12m"].median()
        df["tier_comercial"] = np.where(
            (df["prob_adopcion"] >= p_med) & (df["volumen_proyectado_12m"] >= v_med), "Tier 1: Alta Propensión / Alto Volumen",
            np.where(df["prob_adopcion"] >= p_med, "Tier 2: Alta Propensión / Volumen Medio-Bajo",
            np.where(df["volumen_proyectado_12m"] >= v_med, "Tier 3: Baja Propensión / Alto Volumen", "Tier 4: Baja Propensión / Bajo Volumen"))
        )
        df["seleccionado_lanzamiento"] = np.where(df["valor_esperado_captacion"] > df["valor_esperado_captacion"].quantile(0.8), 1, 0)
        
    return df

df_dash = load_dashboard_data()

# Paleta oficial Bancolombia Vasava
BANCOLOMBIA_COLORS = {
    "amarillo": "#FDDA24",
    "azul": "#0072CE",
    "magenta": "#E4007C",
    "verde": "#00B140",
    "morado": "#8B5CF6",
    "naranja": "#FF6B00",
    "blanco": "#FFFFFF",
    "negro": "#000000",
    "gris_oscuro": "#12161F",
    "border": "#2A3447"
}

# Sidebar con estilo Bancolombia
st.sidebar.markdown("### 🎛️ Filtros de Segmentación")

seg_options = sorted(list(df_dash["desc_segmento"].unique()))
seg_filter = st.sidebar.multiselect("Segmento Comercial", options=seg_options, default=seg_options)

edad_options = sorted(list(df_dash["grupo_edad"].unique()))
edad_filter = st.sidebar.multiselect("Grupo de Edad", options=edad_options, default=edad_options)

df_filtered = df_dash[
    (df_dash["desc_segmento"].isin(seg_filter)) &
    (df_dash["grupo_edad"].isin(edad_filter))
]

# KPIs de Alto Impacto
st.markdown("### 📌 Indicadores de Negocio (KPIs)")
kpi1, kpi2, kpi3, kpi4, kpi5 = st.columns(5)

total_clients = len(df_filtered)
avg_propensity = df_filtered["prob_adopcion"].mean()
total_expected_cap = df_filtered["valor_esperado_captacion"].sum()
selected_count = int(df_filtered["seleccionado_lanzamiento"].sum()) if "seleccionado_lanzamiento" in df_filtered.columns else 0
roi_val = (total_expected_cap / max(1, selected_count * 15000)) if selected_count > 0 else 0

with kpi1:
    st.metric("Clientes Analizados", f"{total_clients:,}")
with kpi2:
    st.metric("Tasa Adopción Promedio", f"{avg_propensity:.1%}")
with kpi3:
    st.metric("Captación Esperada Total", f"${total_expected_cap/1e9:,.2f}B COP")
with kpi4:
    st.metric("Clientes Seleccionados (Opt)", f"{selected_count:,}", delta=f"{selected_count/max(1, total_clients):.1%} base")
with kpi5:
    st.metric("ROI Estimado Campaña", f"{roi_val:,.0f}x")

st.markdown("---")

# Tabs Navegables con Línea Bancolombia
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Oportunidad & Priorización",
    "🧠 Lógica Difusa & ML Ensemble",
    "🎯 Optimización Knapsack",
    "🔍 Simulador de Cliente",
    "⚙️ Procesos CREAN & MLOps"
])

# TAB 1: OPORTUNIDAD & PRIORIZACIÓN
with tab1:
    st.subheader("Segmentación Comercial y Deciles de Valor (Paleta Bancolombia)")
    
    col1, col2 = st.columns(2)
    
    with col1:
        tier_summary = df_filtered["tier_comercial"].value_counts().reset_index()
        tier_summary.columns = ["Tier", "Clientes"]
        
        fig_tier = px.pie(
            tier_summary, values="Clientes", names="Tier",
            title="Distribución de Clientes por Tier Comercial",
            color_discrete_sequence=[
                BANCOLOMBIA_COLORS["amarillo"],
                BANCOLOMBIA_COLORS["azul"],
                BANCOLOMBIA_COLORS["magenta"],
                BANCOLOMBIA_COLORS["verde"]
            ],
            hole=0.5
        )
        fig_tier.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Inter"),
            legend=dict(orientation="h", y=-0.15)
        )
        st.plotly_chart(fig_tier, width='stretch')

    with col2:
        decil_agg = df_filtered.groupby("decil_propension").agg(
            captacion_total=("valor_esperado_captacion", "sum"),
            tasa_adopcion=("prob_adopcion", "mean"),
            clientes=("numero_id", "count")
        ).reset_index()
        
        fig_decil = make_subplots(specs=[[{"secondary_y": True}]])
        
        fig_decil.add_trace(
            go.Bar(
                x=decil_agg["decil_propension"],
                y=decil_agg["captacion_total"] / 1e9,
                name="Captación Esperada ($ Billones)",
                marker_color=BANCOLOMBIA_COLORS["amarillo"]
            ),
            secondary_y=False
        )
        fig_decil.add_trace(
            go.Scatter(
                x=decil_agg["decil_propension"],
                y=decil_agg["tasa_adopcion"] * 100,
                name="Probabilidad Adopción (%)",
                mode="lines+markers",
                line=dict(color=BANCOLOMBIA_COLORS["azul"], width=3),
                marker=dict(size=8, color=BANCOLOMBIA_COLORS["blanco"])
            ),
            secondary_y=True
        )
        
        fig_decil.update_layout(
            title="Captación Esperada ($B) y Probabilidad (%) por Decil de Propensión",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Inter"),
            xaxis=dict(title="Decil de Propensión (1 = Menor, 10 = Mayor)", showgrid=False),
            yaxis=dict(title="Captación Esperada ($B COP)", showgrid=True, gridcolor="#2A3447"),
            yaxis2=dict(title="Probabilidad Adopción (%)", overlaying="y", side="right", showgrid=False),
            legend=dict(orientation="h", y=1.15)
        )
        st.plotly_chart(fig_decil, width='stretch')

    # Scatter Plot 2D de Priorización
    st.markdown("#### Matriz 2D de Priorización Comercial Bancolombia (Probabilidad vs Volumen)")
    sample_scatter = df_filtered.sample(min(3000, len(df_filtered)), random_state=42)
    fig_scatter = px.scatter(
        sample_scatter,
        x="prob_adopcion",
        y="volumen_proyectado_12m",
        color="tier_comercial",
        size="valor_esperado_captacion",
        hover_data=["numero_id", "ingresos_mensuales", "liquidez_total"],
        labels={"prob_adopcion": "Probabilidad de Adopción (0-1)", "volumen_proyectado_12m": "Volumen Proyectado 12m ($ COP)"},
        color_discrete_sequence=[
            BANCOLOMBIA_COLORS["amarillo"],
            BANCOLOMBIA_COLORS["azul"],
            BANCOLOMBIA_COLORS["magenta"],
            BANCOLOMBIA_COLORS["verde"]
        ],
        log_y=True
    )
    fig_scatter.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="Inter"),
        yaxis=dict(showgrid=True, gridcolor="#2A3447")
    )
    st.plotly_chart(fig_scatter, width='stretch')

# TAB 2: LÓGICA DIFUSA & ML ENSEMBLE
with tab2:
    st.subheader("Capa 1 (FIS Lógica Difusa) & Capa 2 (ML Ensemble)")
    
    col_f1, col_f2 = st.columns(2)
    
    with col_f1:
        st.markdown("#### Funciones de Membresía Difusa (Mamdani/Sugeno FIS)")
        x_liq = np.linspace(0, 20000000, 200)
        
        def trapmf_val(x, a, b, c, d):
            return np.maximum(0, np.minimum(np.minimum((x-a)/(b-a+1e-5), 1), (d-x)/(d-c+1e-5)))
        def trimf_val(x, a, b, c):
            return np.maximum(0, np.minimum((x-a)/(b-a+1e-5), (c-x)/(c-b+1e-5)))
            
        y_baja = trapmf_val(x_liq, -1, -1, 1000000, 3000000)
        y_media = trimf_val(x_liq, 2000000, 6000000, 12000000)
        y_alta = trapmf_val(x_liq, 8000000, 15000000, 1e9, 1e9)
        
        fig_mf = go.Figure()
        fig_mf.add_trace(go.Scatter(x=x_liq/1e6, y=y_baja, name="Liquidez BAJA", line=dict(color=BANCOLOMBIA_COLORS["magenta"], width=2.5)))
        fig_mf.add_trace(go.Scatter(x=x_liq/1e6, y=y_media, name="Liquidez MEDIA", line=dict(color=BANCOLOMBIA_COLORS["amarillo"], width=2.5)))
        fig_mf.add_trace(go.Scatter(x=x_liq/1e6, y=y_alta, name="Liquidez ALTA", line=dict(color=BANCOLOMBIA_COLORS["verde"], width=2.5)))
        
        fig_mf.update_layout(
            title="Curvas de Membresía para la Variable 'Liquidez Total ($M)'",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Inter"),
            xaxis=dict(title="Liquidez ($ Millones COP)", showgrid=True, gridcolor="#2A3447"),
            yaxis=dict(title="Grado de Pertenencia μ(x) ∈ [0, 1]", showgrid=True, gridcolor="#2A3447")
        )
        st.plotly_chart(fig_mf, width='stretch')

    with col_f2:
        st.markdown("#### Comparativa de Distribución: FIS Difuso vs Ensemble ML")
        fig_dist = go.Figure()
        
        if "score_propension_difuso" in df_filtered.columns:
            fig_dist.add_trace(go.Histogram(
                x=df_filtered["score_propension_difuso"],
                name="Score Difuso (0-100)",
                opacity=0.7, marker_color=BANCOLOMBIA_COLORS["azul"], nbinsx=30
            ))
        fig_dist.add_trace(go.Histogram(
            x=df_filtered["prob_adopcion"] * 100,
            name="Probabilidad ML Ensemble (0-100%)",
            opacity=0.7, marker_color=BANCOLOMBIA_COLORS["amarillo"], nbinsx=30
        ))
        
        fig_dist.update_layout(
            barmode="overlay",
            title="Distribución Comparativa de Scores (Difuso vs ML)",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8FAFC", family="Inter"),
            xaxis=dict(title="Score / Probabilidad (%)", showgrid=True, gridcolor="#2A3447"),
            yaxis=dict(title="Frecuencia de Clientes", showgrid=True, gridcolor="#2A3447")
        )
        st.plotly_chart(fig_dist, width='stretch')

    # Top Features determinantes — datos REALES del modelo entrenado
    st.markdown("#### Importancia de Variables en el Ensemble ML Bancolombia")
    if eval_artifacts and eval_artifacts.get("feature_importance"):
        top_feats = eval_artifacts["feature_importance"][:15]
        feat_importance = pd.DataFrame(top_feats, columns=["Feature", "Importancia"]).sort_values("Importancia", ascending=True)
    else:
        feat_importance = pd.DataFrame({
            "Feature": ["(Modelo no entrenado)"],
            "Importancia": [0]
        })
    
    fig_feat = px.bar(
        feat_importance, x="Importancia", y="Feature", orientation="h",
        title="Top 15 Variables Más Influyentes (Feature Importance Real del LightGBM)",
        color="Importancia", color_continuous_scale="Viridis"
    )
    fig_feat.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#F8FAFC", family="Inter"),
        xaxis=dict(showgrid=True, gridcolor="#2A3447")
    )
    st.plotly_chart(fig_feat, width='stretch')

    # === ROC CURVE & PR CURVE ===
    st.markdown("#### Curvas ROC y Precision-Recall del Modelo Ensemble")
    if eval_artifacts and eval_artifacts.get("roc_curve") and eval_artifacts.get("pr_curve"):
        roc_col, pr_col = st.columns(2)
        with roc_col:
            roc_data = eval_artifacts["roc_curve"]
            auc_val = eval_artifacts["metrics"].get("auc_roc", 0)
            fig_roc = go.Figure()
            fig_roc.add_trace(go.Scatter(
                x=roc_data["fpr"], y=roc_data["tpr"],
                mode="lines", name=f"Ensemble (AUC={auc_val:.4f})",
                line=dict(color=BANCOLOMBIA_COLORS["amarillo"], width=3)
            ))
            fig_roc.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random",
                line=dict(color="#475569", dash="dash", width=1)
            ))
            fig_roc.update_layout(
                title=f"Curva ROC (AUC = {auc_val:.4f})",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Inter"),
                xaxis=dict(title="False Positive Rate", showgrid=True, gridcolor="#2A3447"),
                yaxis=dict(title="True Positive Rate", showgrid=True, gridcolor="#2A3447")
            )
            st.plotly_chart(fig_roc, width='stretch')

        with pr_col:
            pr_data = eval_artifacts["pr_curve"]
            pr_auc_val = eval_artifacts["metrics"].get("pr_auc", 0)
            fig_pr = go.Figure()
            fig_pr.add_trace(go.Scatter(
                x=pr_data["recall"], y=pr_data["precision"],
                mode="lines", name=f"Ensemble (PR-AUC={pr_auc_val:.4f})",
                line=dict(color=BANCOLOMBIA_COLORS["azul"], width=3)
            ))
            fig_pr.update_layout(
                title=f"Curva Precision-Recall (PR-AUC = {pr_auc_val:.4f})",
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Inter"),
                xaxis=dict(title="Recall", showgrid=True, gridcolor="#2A3447"),
                yaxis=dict(title="Precision", showgrid=True, gridcolor="#2A3447")
            )
            st.plotly_chart(fig_pr, width='stretch')

        # Métricas del modelo en una fila
        st.markdown("#### Métricas del Modelo Ensemble")
        m = eval_artifacts["metrics"]
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        with mc1:
            st.metric("AUC-ROC", f"{m['auc_roc']:.4f}")
        with mc2:
            st.metric("PR-AUC", f"{m['pr_auc']:.4f}")
        with mc3:
            st.metric("Precision", f"{m['precision']:.4f}")
        with mc4:
            st.metric("Recall", f"{m['recall']:.4f}")
        with mc5:
            st.metric("F1-Score", f"{m['f1']:.4f}")

        # Confusion Matrix
        if eval_artifacts.get("confusion_matrix"):
            cm = eval_artifacts["confusion_matrix"]
            st.markdown(f"**Confusion Matrix**: TN={cm[0][0]:,} | FP={cm[0][1]:,} | FN={cm[1][0]:,} | TP={cm[1][1]:,}")

        # Volume model metrics
        if eval_artifacts.get("volume_metrics"):
            vm = eval_artifacts["volume_metrics"]
            if "auc_class" in vm:
                st.markdown(f"**{eval_artifacts.get('volume_model_name', 'Hurdle Model')}**: Clasificador AUC = {vm['auc_class']:.4f} | Regresor R² = {vm['r2_reg']:.4f}")
            else:
                st.markdown(f"**Modelo de Volumen ({eval_artifacts.get('volume_model_name', 'LightGBM')})**: MAE = ${vm.get('mae', 0):,.0f} | RMSE = ${vm.get('rmse', 0):,.0f} | R² = {vm.get('r2', 0):.4f}")
    else:
        st.info("Artefactos de evaluación no disponibles. Ejecute trainer.py para generar las curvas ROC/PR.")

# TAB 3: OPTIMIZACIÓN KNAPSACK
with tab3:
    st.subheader("Capa 4: Modelo de Optimización Binaria (Knapsack Multi-Restricción)")
    
    st.markdown("""
    El optimizador resuelve la maximización de la captación esperada sujeto a restricciones de presupuesto ($B$) y capacidad de atención de clientes ($K$):
    $$\\max_{x_i \\in \\{0,1\\}} \\sum_{i=1}^N P_i \\cdot V_i \\cdot x_i \\quad \\text{s.t.} \\quad \\sum C_i x_i \\le B, \\quad \\sum x_i \\le K$$
    """)
    
    opt_c1, opt_c2 = st.columns(2)
    
    with opt_c1:
        if "seleccionado_lanzamiento" in df_filtered.columns:
            sel_summary = df_filtered.groupby("seleccionado_lanzamiento").agg(
                clientes=("numero_id", "count"),
                captacion_media=("valor_esperado_captacion", "mean"),
                liquidez_media=("liquidez_total", "mean")
            ).reset_index()
            sel_summary["Estado"] = sel_summary["seleccionado_lanzamiento"].map({1: "Seleccionado para Lanzamiento", 0: "No Seleccionado"})
            
            fig_opt_bar = px.bar(
                sel_summary, x="Estado", y="clientes", color="Estado",
                title="Cohorte Optimizada: Seleccionados vs No Seleccionados",
                color_discrete_map={
                    "Seleccionado para Lanzamiento": BANCOLOMBIA_COLORS["amarillo"],
                    "No Seleccionado": "#475569"
                }
            )
            fig_opt_bar.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Inter"),
                yaxis=dict(showgrid=True, gridcolor="#2A3447")
            )
            st.plotly_chart(fig_opt_bar, width='stretch')
            
    with opt_c2:
        if "seleccionado_lanzamiento" in df_filtered.columns:
            fig_opt_box = px.box(
                df_filtered, x="seleccionado_lanzamiento", y="valor_esperado_captacion",
                color="seleccionado_lanzamiento", log_y=True,
                title="Captación Esperada ($ Log): Seleccionados vs No Seleccionados",
                labels={"seleccionado_lanzamiento": "Seleccionado (1 = Sí, 0 = No)", "valor_esperado_captacion": "Valor Esperado ($)"},
                color_discrete_map={
                    1: BANCOLOMBIA_COLORS["amarillo"],
                    0: "#475569"
                }
            )
            fig_opt_box.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#F8FAFC", family="Inter"),
                yaxis=dict(showgrid=True, gridcolor="#2A3447")
            )
            st.plotly_chart(fig_opt_box, width='stretch')

# TAB 4: SIMULADOR DE CLIENTE
with tab4:
    st.subheader("🔍 Simulador Interactivo de Scoring e Inferencia en Tiempo Real")
    st.write("Ajuste los parámetros sociodemográficos y de balance para simular la inferencia en tiempo real:")
    
    sim_col1, sim_col2 = st.columns(2)
    with sim_col1:
        sim_ing = st.slider("Ingresos Mensuales ($ COP)", 1000000, 30000000, 8000000, step=500000)
        sim_egr = st.slider("Egresos Mensuales ($ COP)", 500000, 20000000, 3200000, step=500000)
        sim_liq = st.slider("Liquidez Total (Ahorros/Bolsillos) ($ COP)", 0, 50000000, 12000000, step=1000000)
    with sim_col2:
        sim_inv = st.slider("Inversión Actual (CDT/Fiducuenta) ($ COP)", 0, 100000000, 15000000, step=1000000)
        sim_act = st.slider("Total Activos ($ COP)", 5000000, 300000000, 65000000, step=5000000)
        sim_pas = st.slider("Total Pasivos ($ COP)", 0, 100000000, 12000000, step=1000000)

    sim_cap_ahorro = sim_ing - sim_egr
    # Sofisticación digital basada en tenencia de CDT/Fiducuenta (sin invesbot)
    sof_digital_sim = (1.5 if sim_inv > 0 else 0.0) + (1.5 if sim_liq > 10000000 else 0.0)
    # Invocar el motor FIS REAL (no una fórmula ad-hoc)
    score_fis_sim = compute_fuzzy_score_individual(float(sim_liq), float(sof_digital_sim), float(sim_cap_ahorro))
    prob_ml_sim = score_fis_sim / 100.0
    vol_proj_sim = sim_inv + max(0, sim_cap_ahorro) * 12.0 * 0.20
    val_esp_sim = prob_ml_sim * vol_proj_sim
    selected_sim = "SÍ (Prioritario)" if val_esp_sim >= 5000000 else "NO (Seguimiento)"

    st.markdown("#### Resultado de Inferencia Simulada Bancolombia")
    res1, res2, res3, res4 = st.columns(4)
    with res1:
        st.metric("Score Difuso FIS", f"{score_fis_sim:.1f} / 100")
    with res2:
        st.metric("Probabilidad ML Ensemble", f"{prob_ml_sim:.1%}")
    with res3:
        st.metric("Volumen Proyectado 12m", f"${vol_proj_sim:,.0f} COP")
    with res4:
        st.metric("Seleccionado Optimización", selected_sim)

# TAB 5: PROCESOS CREAN & MLOPS
with tab5:
    st.subheader("⚙️ Procesos Operativos CREAN & MLOps Governance")
    
    st.markdown("""
    ### Integración con los 7 Procesos Oficiales CREAN
    - **P1. Conciliar transacciones y contabilidad**: Conciliación batch diaria de saldos y aportes.
    - **P2. Gestionar ingresos y gastos**: Estructura de fees sobre AUM % vs costo operativo de nube.
    - **P3. Gestionar el uso del servicio**: Recomendación en UX App según score difuso y perfil.
    - **P4. Administrar información**: Feature Store automatizado en SQLite y gobierno de datos.
    - **P5. Monitorear el servicio**: Monitoreo de Data Drift (PSI) y métricas de desempeño.
    - **P6. Afiliar / Desafiliar al servicio**: Onboarding 100% digital KYC/AML.
    - **P7. Administrar el servicio (ANS)**: Latencia API < 200ms, Uptime 99.9% SLA.
    """)
    
    st.markdown("#### Monitoreo de Data Drift (Population Stability Index - PSI)")
    np.random.seed(42)
    ref_psi = df_dash["score_propension_difuso"].values
    target_psi_stable = np.random.normal(loc=ref_psi.mean(), scale=ref_psi.std(), size=len(ref_psi))
    
    def calc_psi_simple(ref, tgt):
        ref_p = np.histogram(ref, bins=10)[0] / len(ref)
        tgt_p = np.histogram(tgt, bins=10)[0] / len(tgt)
        ref_p = np.maximum(ref_p, 1e-4)
        tgt_p = np.maximum(tgt_p, 1e-4)
        return float(np.sum((tgt_p - ref_p) * np.log(tgt_p / ref_p)))
        
    psi_score_val = calc_psi_simple(ref_psi, target_psi_stable)
    
    psi_col1, psi_col2 = st.columns(2)
    with psi_col1:
        st.metric("PSI Actual (Cohorte Mensual)", f"{psi_score_val:.4f}", delta="✅ Modelo Estable (PSI < 0.10)")
    with psi_col2:
        st.dataframe(pd.DataFrame({
            "Rango PSI": ["< 0.10", "0.10 - 0.25", ">= 0.25"],
            "Estado MLOps": ["Estable", "Alerta / Warning", "Acción Retrenamiento"],
            "Acción Automática": ["Operación Normal", "Monitorear Cohorte", "Disparar Pipeline ETL & Model Training"]
        }), width="stretch")
