# 🚀 CREAN - App de Inversiones: Solución Analítica Máster

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.31+-FF4B4B.svg)](https://streamlit.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.3+-42a5f5.svg)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0+-blueviolet.svg)](https://xgboost.readthedocs.io/)

Este repositorio contiene la solución técnica integral y escalable para el reto **"Lanzamiento App de Inversiones CREAN"**. El proyecto aborda la problemática desde una perspectiva *end-to-end*, combinando ingeniería de datos, modelado predictivo, inferencia difusa, optimización matemática y una capa de consumo orientada al negocio.

---

## 📖 1. Presentación del Reto y Solución Planteada

**El Desafío:**
Bancolombia lanzará una nueva App de inversiones ("Invesbot"). Ante la imposibilidad operativa y financiera de lanzar la campaña de adopción a los 860,000 clientes activos de forma simultánea, se requiere una estrategia de priorización. El objetivo es identificar a los clientes con mayor **propensión a la adopción digital** y mayor **capacidad/volumen de inversión**, maximizando la captación esperada bajo restricciones de presupuesto ($50M COP) y capacidad operativa (15,000 clientes).

**La Solución Planteada (Comité de Expertos):**
Se diseñó un motor de decisión en **4 Capas Analíticas**:
1. **Capa 1 (Inferencia Difusa - FIS):** Un modelo de reglas heurísticas (Mamdani/Sugeno) que evalúa el perfil de adopción digital y capacidad de ahorro ante ausencia de datos observacionales maduros.
2. **Capa 2 (Propensión ML):** Un *Ensemble* (LightGBM + XGBoost + Regresión Logística) que predice la probabilidad de adopción digital, utilizando *target proxies* depurados mediante un riguroso control de *data leakage*.
3. **Capa 3 (Hurdle Model para Volumen):** Un modelo en dos etapas que resuelve la inflación de ceros en el sector bancario. Primero, predice si habrá crecimiento de inversión, y segundo, estima el volumen esperado ($\ln(1 + \Delta)$), sumado a una proyección financiera base.
4. **Capa 4 (Optimización Knapsack):** Un algoritmo heurístico de maximización combinatoria (*0-1 Knapsack Multi-constraint*) que selecciona la cohorte óptima respetando las restricciones de CAC y capacidad.

---

## 🧠 2. Metodología de Trabajo y Transparencia

La solución fue desarrollada priorizando la **transparencia analítica** y el **rigor metodológico**:
- **Doubt-Driven Development & Prevención de Leakage:** Se excluyeron sistemáticamente variables directas del *target* (e.g., saldos de Invesbot) en la etapa de entrenamiento predictivo para evitar modelos sobreajustados e inútiles en producción.
- **Modelado en Dos Etapas (Hurdle):** En lugar de forzar un regresor lineal sobre datos inflados por ceros (*zero-inflated*), se aplicó un enfoque estadísticamente transparente separando la clasificación de propensión al crecimiento de la regresión de magnitud.
- **Auditoría LLM-as-a-Judge:** Se aplicó una rúbrica de evaluación automatizada al final del ciclo de vida para validar métricas de desempeño, completitud funcional e impacto en negocio, asegurando que la solución final supere los estándares requeridos (Score final: 8.3/10).

---

## 🏗️ 3. Estructura del Proyecto

El repositorio sigue principios de *Clean Architecture* aplicados a ciencia de datos:

- 📂 [**`definition/`**](definition/): Documentación funcional, arquitectónica, rúbricas de evaluación y mapas de procesos MLOps.
- 📂 [**`src/data_engineering/`**](src/data_engineering/): [Ver README.md](src/data_engineering/README.md) - Extracción de SQLite, agregaciones, Feature Engineering e imputación.
- 📂 [**`src/ml_modeling/`**](src/ml_modeling/): [Ver README.md](src/ml_modeling/README.md) - Sistema Difuso, Modelos Supervisados (Propensión y Volumen) y Optimizador Combinatorio.
- 📂 [**`src/dashboard/`**](src/dashboard/): [Ver README.md](src/dashboard/README.md) - Aplicación interactiva en Streamlit para simulación en tiempo real y KPIs de negocio.

---

## 🚀 4. Reproducibilidad y Ejecución

La solución es 100% reproducible y orquestable mediante comandos de consola.

```bash
# 1. Configurar entorno e instalar dependencias
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Ejecutar Pipeline de Datos (ETL & Feature Engineering)
python src/data_engineering/pipeline.py

# 3. Entrenar Modelos, evaluar ROI y generar dataset inferido
python src/ml_modeling/trainer.py

# 4. Levantar Dashboard (Interfaz Visual)
streamlit run src/dashboard/app.py
```

---

## 🔮 5. Next Steps y Madurez MLOps (Roadmap)

Si bien la solución presenta un alto grado de madurez técnica para una prueba de concepto, se identifican las siguientes áreas de evolución hacia un despliegue en producción continuo (Nivel MLOps 2):

1. **Test A/B para Sustitución del Target Proxy:** 
   Reemplazar la definición heurística del *proxy* de adopción digital mediante experimentación activa (A/B testing) de la campaña en una muestra control, permitiendo entrenar sobre señales de conversión reales.
2. **Validación Out-of-Time (OOT):** 
   Transicionar de una validación temporal estática (Time-Series Split) a validaciones retrospectivas rigurosas midiendo decaimiento del modelo a 3, 6 y 12 meses.
3. **Monitoreo de Data Drift:** 
   Implementar herramientas como *Evidently AI* para vigilar las distribuciones de variables demográficas y transaccionales en ingestas semanales.
4. **Pipeline CI/CD y Testing (TDD):** 
   Integrar un suite completo de pruebas unitarias (`pytest`) que certifique que las reglas de negocio del *optimizador matemático* y el límite logarítmico del *Hurdle Model* se respetan ante nuevas versiones del código.
