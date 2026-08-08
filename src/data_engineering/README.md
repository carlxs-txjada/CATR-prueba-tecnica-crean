# 🛠️ Data Engineering Pipeline

Este módulo encapsula el proceso iterativo de ingesta, transformación (ETL), y consolidación de *Feature Engineering* para alimentar el motor analítico de la App de Inversiones CREAN.

## 📌 Funcionalidad Principal
El script orquestador `pipeline.py` es responsable de:
1. **Extracción y Lectura de Datos:** Conecta y extrae información desde las 5 bases de datos transaccionales de Bancolombia (`crean_aho_cte.db`, `crean_bolsillos.db`, `crean_fiducuenta.db`, `crean_inv_virtual_cdt.db`, `invesbot.db`) mediante conectores SQL `sqlite3`.
2. **Feature Engineering Longitudinal:** Construye variables de recencia, frecuencia, promedios móviles, y *momentum* (derivadas de variaciones entre 3M vs 6M) para cada producto financiero.
3. **Imputación y Join Universal:** Une los conjuntos transaccionales con la demografía maestra utilizando `numero_id` como pivote universal, aplicando imputación defensiva de nulos.
4. **Target Proxy Engineering:** Define la lógica de validación de los targets objetivo garantizando que las variables independientes ($X$) estén libres de contaminación o *data leakage* por parte de las variables dependientes ($y$).

## 🧩 Diseño y Decisiones Clave (Transparencia)
- **Prevención de Data Leakage:** Una de las decisiones de diseño arquitectónico fundamentales fue la remoción intencional de variables transaccionales de Invesbot (ej. `invesbot_saldo_actual`) del vector $X$ durante la consolidación para entrenamiento, debido a que estas constituyen el $y$ de predicción, garantizando así un modelo analítico transparente y justo.
- **Ratios Avanzados:** Se crearon agregaciones transversales inter-producto como `ratio_liquidez_egresos` o `volatilidad_global` para enriquecer la discriminación de los perfiles de riesgo y liquidez.

## 🚀 Uso

El pipeline procesa los esquemas de la carpeta `data/` y consolida los resultados en un archivo optimizado por columnas.

```bash
# Ejecutar desde la raíz del proyecto
python src/data_engineering/pipeline.py
```

El resultado final se persistirá como: `data/consolidated_features.parquet`.
