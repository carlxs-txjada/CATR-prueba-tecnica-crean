# 📊 Dashboard: Interfaz Visual y Consumo (Capa 5)

Este módulo es la interfaz gráfica y de toma de decisiones diseñada para los gerentes de producto, equipos de negocio y de adopción digital de CREAN. Aterriza los hallazgos abstractos del motor analítico en una herramienta visual de alto impacto, interactiva y segmentable.

## 📌 Funcionalidad Principal

La interfaz ha sido construida bajo `Streamlit` y estructurada en *tabs* para presentar gradualmente la complejidad analítica:
1. **Resumen Demográfico:** Permite visualizar cortes por grupo de edad y segmento comercial sobre toda la base procesada, interactuando con los macro-agregadores del total de capital que gestionan en pasivos y liquidez.
2. **Matriz Estratégica (Tiers):** Clasifica visualmente a cada cliente en Cuadrantes (Tiers) según su cruce entre Propensión de Adopción (ML Classifier) y Volumen de Captación Proyectado (ML Regressor / Hurdle Model), permitiendo segmentar el tipo de campaña idónea.
3. **Métricas del Modelo & KPIs:** Despliega métricas robustas calculadas *out-of-fold* (AUC-ROC, F1-Score, R²) en directo y el impacto esperado en pesos (COP).
4. **Validación del Optimizado (Capa 4):** Contrasta el universo de los $K$ clientes seleccionados para lanzamiento vs. los rechazados por el *Knapsack*, demostrando gráficamente su mayor eficiencia en captación por ROI.
5. **Simulador Interactivo:** Interfaz para el *Business Testing* en tiempo real, donde al modificar barras de saldo el modelo Lógico-Difuso (*Fuzzy Inference Engine*) computa el *Score* de afinidad *on-the-fly*.

## 🎨 Aspectos de UX/UI
Se integró de forma estricta la paleta visual (Vasava / Colores Corporativos) solicitada por los lineamientos del equipo de desarrollo, empleando *Glassmorphism* ligero y gráficos avanzados impulsados por `Plotly`.

## 🚀 Uso

Asegúrese de que el pipeline de ML ha corrido previamente y existe el archivo `data/scored_customers.parquet` antes de levantar el servidor web:

```bash
# Ejecutar desde la raíz del proyecto
streamlit run src/dashboard/app.py
```

El aplicativo estará disponible localmente en `http://localhost:8501`.
