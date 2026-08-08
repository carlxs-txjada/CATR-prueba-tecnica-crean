# Definición Formal del Problema: App de Inversiones CREAN

## 1. Contexto Institucional

El equipo **CREAN (Creación y Aceleración de Nuevos Negocios)** se encuentra preparando el lanzamiento de una nueva App de inversiones orientada a clientes actuales del banco. No existe precedente de este producto, por lo tanto no se dispone de etiquetas históricas de adopción ("adoptó / no adoptó"), lo cual convierte el problema en uno de **estimación bajo incertidumbre epistémica**.

## 2. Formulación Matemática

### 2.1 Variables Observables

Sea $C = \{c_1, c_2, \dots, c_N\}$ el universo de $N = 860{,}223$ clientes bancarios. Para cada cliente $c_i$ se observa:

- **Vector sociodemográfico** $S_i \in \mathbb{R}^4$: segmento, edad, género, tipo de vivienda (codificados).
- **Vector patrimonial** $B_i \in \mathbb{R}^5$: ingresos mensuales, egresos mensuales, activos totales, pasivos totales, patrimonio.
- **Matrices temporales de saldo** $\mathbf{P}_{i} \in \mathbb{R}^{K \times T}$ para $K = 5$ productos financieros (ahorros/corriente, bolsillos, fiducuenta, CDT, Invesbot) observados en $T$ cortes temporales dentro de la ventana $[t_0, t_T]$ con $t_0 = $ 2025-06-01 y $t_T \approx$ 2026-06-30.
- **Estimador de ingresos transaccional** $\hat{I}_i \in \mathbb{R}^+$.

### 2.2 Problema 1 — Propensión a la Adopción (Scoring Híbrido)

Dado que **no existe variable target binaria**, se abordan dos caminos complementarios:

#### Camino A: Sistema de Inferencia Difusa (Caja Blanca)

Se construye un FIS Mamdani/Sugeno con tres variables lingüísticas de entrada:

$$\mu_{\text{Liquidez}}(x): \mathbb{R}^+ \to [0,1], \quad \mu_{\text{Sofisticación}}(x): \{0,\ldots,4\} \to [0,1], \quad \mu_{\text{Capacidad}}(x): \mathbb{R} \to [0,1]$$

Aplicando una base de reglas $\mathcal{R} = \{R_1, \ldots, R_7\}$ del tipo:

$$R_k: \text{SI } A_k \text{ ENTONCES } s_k \in [0, 100]$$

Con desfuzzificación por promedio ponderado (Sugeno):

$$\text{Score}_i^{\text{fuzzy}} = \frac{\sum_{k=1}^{|\mathcal{R}|} w_k(X_i) \cdot s_k}{\sum_{k=1}^{|\mathcal{R}|} w_k(X_i)}$$

#### Camino B: Modelo Supervisado (Proxy Target)

Se define un proxy target $y_i^{\text{proxy}} \in \{0, 1\}$ basado en la tenencia de productos de inversión digital:

$$y_i^{\text{proxy}} = \mathbb{1}[\text{tiene\_invesbot}_i \lor (\text{inversión\_total}_i > 0 \land \text{liquidez}_i \geq \tau)]$$

> **SUPUESTO DOCUMENTADO**: El umbral $\tau = 2{,}000{,}000$ COP fue calibrado heurísticamente al percentil ~60 de la distribución de `liquidez_total`. Este umbral deberá recalibrarse con datos reales de adopción post-lanzamiento.

> **CORRECCIÓN OBLIGATORIA**: Las features `invesbot_*` deben excluirse del vector de entrada $X_i$ para evitar data leakage, dado que participan en la definición de $y_i^{\text{proxy}}$.

### 2.3 Problema 2 — Volumen Potencial de Inversión a 12 Meses

Se estima el monto potencial $V_i \geq 0$ que el cliente podría canalizar a la App de Inversiones en un horizonte de 12 meses. Se utilizan dos enfoques complementarios:

1. **Proyección financiera directa** (determinística):
   $$V_i^{\text{base}} = \text{inversión\_actual\_total}_i + \alpha \cdot \max(0, \text{capacidad\_ahorro}_i) \cdot 12$$
   donde $\alpha = 0.20$ es la tasa de conversión de ahorro disponible a inversión.

2. **Modelo de regresión supervisado** (ML): sobre la proyección ajustada por tendencia de saldo.

### 2.4 Problema 3 — Optimización Comercial del Lanzamiento

Dado un presupuesto de campaña $B > 0$ y una capacidad operativa de onboarding $K > 0$:

$$\max_{x \in \{0,1\}^N} \sum_{i=1}^{N} P_i \cdot V_i \cdot x_i$$

$$\text{s.a.} \quad \sum_{i=1}^{N} C_i \cdot x_i \leq B, \quad \sum_{i=1}^{N} x_i \leq K$$

Donde $P_i$ es la probabilidad de adopción (FIS o ML), $V_i$ es el volumen proyectado, $C_i$ es el costo de adquisición del cliente $i$, y $x_i$ es la variable de decisión binaria.

## 3. Alcance

### 3.1 Dentro del Alcance (In-Scope)

- Integración de las 7 fuentes de datos SQLite por `numero_id`.
- Feature engineering temporal (RFM: Recencia, Frecuencia, Monetario) y ratios financieros derivados.
- Sistema de Inferencia Difusa para scoring interpretable de propensión.
- Modelos supervisados de clasificación (LightGBM/XGBoost) y regresión de volumen.
- Optimización matemática de la cohorte de lanzamiento (Knapsack binario multi-restricción).
- Mapeo operativo a los 7 procesos de CREAN.
- Esquema de operación MLOps (PSI drift, retrenamiento, SLAs).
- Dashboard interactivo con simulador de scoring.
- Notebook Máster integrado como entregable principal.

### 3.2 Fuera del Alcance (Out-of-Scope)

- Datos transaccionales de movimientos individuales (débitos/créditos/comisiones).
- Fechas de apertura/cancelación de productos.
- Tasas de interés o rentabilidades de CDT/Fiducuenta.
- Telemetría de navegación móvil, logs de clics, NPS.
- Costos operativos internos por proceso CREAN.
- Implementación de la API de inferencia en tiempo real (solo se define la especificación).

## 4. Supuestos Fundamentales

| ID | Supuesto | Justificación | Riesgo si es Incorrecto |
|:---|:---|:---|:---|
| S-01 | La interacción con Invesbot es proxy de adopción digital de inversión. | Invesbot es el servicio digital más cercano al concepto de la nueva App. | Sesgo en las estimaciones de propensión. Mitigación: recalibrar con datos reales post-lanzamiento. |
| S-02 | Clientes sin saldo en un producto no lo poseen. | Ausencia en la tabla transaccional implica no tenencia. | Puede haber clientes inactivos con producto vigente. |
| S-03 | La tasa de conversión ahorro-inversión es α = 0.20. | Benchmark de mercado para productos de inversión minorista en Latam (15–25%). | Sobre/sub-estimación del volumen captado. Sensibilizar con α ∈ [0.10, 0.30]. |
| S-04 | El costo de adquisición C_i es homogéneo ($15,000 COP/cliente). | Simplificación. En producción el CAC varía por canal. | El Knapsack degenera a ordenar por beneficio bruto. Extender a costos heterogéneos. |
| S-05 | Los datos de saldo representan fotos mensuales comparables. | El rango de fechas únicas (37–391) sugiere frecuencias mixtas. | Distorsión en promedios temporales. Normalizar por frecuencia real de observación. |
