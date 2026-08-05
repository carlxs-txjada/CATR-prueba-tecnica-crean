---
name: crean-data-pipeline
description: Protocol for SQLite data ingestion, cleaning, aggregation, feature engineering, and unifications by numero_id across CREAN datasets.
---

# CREAN Data Engineering & Feature Pipeline Skill

This skill provides guidelines and patterns for processing the 7 SQLite databases (`clientes`, `crean_aho_cte`, `crean_bolsillos`, `crean_fiducuenta`, `crean_inv_virtual_cdt`, `estimador_ing`, `invesbot`).

## Key Principles
1. **Primary Key Alignment**: All datasets join on `numero_id`. Ensure outer joins preserve customer scope (860,223 unique customers in `clientes`).
2. **Aggregations & Time-Series Features**:
   - For transactional tables (`crean_aho_cte`, `crean_bolsillos`, `crean_fiducuenta`, `crean_inv_virtual_cdt`, `invesbot`), compute:
     - Latest balance (`saldo_actual`).
     - Average balance over 3/6/12 months (`saldo_prom_3m`, `saldo_prom_6m`, `saldo_prom_12m`).
     - Volatility / Standard deviation of balance (`saldo_std`).
     - Max & Min balance (`saldo_max`, `saldo_min`).
     - Active months / Recency (`meses_activo`, `ultimo_mes_activo`).
3. **Derived Financial Ratios**:
   - `capacidad_ahorro` = `ingresos_mensuales` - `total_egresos_mensuales`.
   - `ratio_endeudamiento` = `total_pasivos` / `total_activos` (handling zero division).
   - `liquidez_total` = `saldo_aho_cte` + `saldo_bolsillos`.
   - `inversion_actual_total` = `saldo_fiducuenta` + `saldo_cdt` + `saldo_invesbot`.
   - `patrimonio_neto` = `total_activos` - `total_pasivos`.
   - `diferencia_ingreso_estimado` = `estimador_ingreso` - `ingresos_mensuales`.
4. **Data Hygiene & Null Handling**:
   - Categoricals (`grupo_edad`, `desc_genero`, `desc_segmento`, `desc_tipo_de_vivienda`): Impute missing with `'DESCONOCIDO'` or mode.
   - Numerics: Fill missing balances with `0.0` (indicates customer does not hold that product).
