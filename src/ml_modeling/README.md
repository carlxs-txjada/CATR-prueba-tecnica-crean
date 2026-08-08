# 🤖 Machine Learning & Optimization Modeling

Este módulo encapsula el núcleo analítico de la solución (Capa 1, 2, 3 y 4), diseñado para inferir propensiones, proyectar volúmenes y priorizar la selección comercial garantizando el retorno de inversión y el respeto a las restricciones presupuestales.

## 📌 Componentes y Arquitectura Analítica

El sistema procesa a cada cliente a través de un *pipeline* escalonado:

1. **Capa 1: Inferencia Difusa (Mamdani/Sugeno) — `fuzzy_inference.py`**
   - **Propósito:** Actuar como un motor de lógica heurística en frío (Cold-Start) mediante una base de reglas humanas.
   - **Técnica:** Calcula el "Grado de Sofisticación Digital" de forma continua para enriquecer la decisión de adopción donde los datos observacionales son escasos.

2. **Capa 2: Propensión de Adopción Digital — `trainer.py`**
   - **Propósito:** Evaluar matemáticamente la probabilidad de que un cliente específico contrate Invesbot.
   - **Técnica:** Un *Super-Ensemble Classifier* compuesto por LightGBM y XGBoost empacados bajo una meta-regresión logística, optimizando hiperparámetros contra *data-leakage*.

3. **Capa 3: Hurdle Model de Proyección de Volumen — `trainer.py`**
   - **Propósito:** Proyectar la captación en dinero esperada por cliente en un horizonte de 12 meses.
   - **Técnica:** Soluciona el problema estadístico de *Zero-Inflation* bancario usando un modelo en dos etapas (*Hurdle Model*):
     - *Clasificador:* ¿El cliente invertirá dinero nuevo ($\Delta > 0$)?
     - *Regresor:* Dado que invertirá, ¿cuál será el $\ln(1 + \Delta)$ de su magnitud esperada? 

4. **Capa 4: Optimización Combinatoria de Campaña — `optimizer.py`**
   - **Propósito:** Seleccionar el universo a impactar de modo que maximice la captación total.
   - **Técnica:** Algoritmo *0-1 Knapsack (Heurístico Voraz)* que respeta restricciones de presupuesto publicitario (CAC) y capacidad máxima de *onboarding*, calculando un valor esperado $E[V] = P(Adopcion) \times Volumen$.

## 🚀 Uso

Entrenar el pipeline completo toma un par de minutos, genera los pesos, imprime métricas detalladas en consola, aplica el *scoring* cruzado sobre toda la base y deposita las inferencias listas para visualización en el *dashboard*.

```bash
# Ejecutar desde la raíz del proyecto
python src/ml_modeling/trainer.py
```

Las predicciones se serializarán en el archivo maestro: `data/scored_customers.parquet`.
