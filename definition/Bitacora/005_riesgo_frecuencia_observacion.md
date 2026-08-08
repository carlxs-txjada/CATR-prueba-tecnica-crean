# Bitácora 005: Riesgo — Frecuencia de Observación Heterogénea en Tablas Transaccionales

```
ID: 005
Fecha: 2026-08-05
Tipo: RIESGO
Agente: expert_data_engineer
Estado: ACEPTADO (riesgo aceptado con mitigación documentada)
```

## Descripción

Las 5 tablas transaccionales tienen frecuencias de observación significativamente diferentes:

| Tabla | Fechas Únicas | Clientes Únicos | Frecuencia Implícita |
|:---|:---:|:---:|:---|
| `crean_aho_cte` | 91 | 475,719 | ~Semanal |
| `crean_bolsillos` | 37 | 260,714 | ~Mensual |
| `crean_fiducuenta` | 64 | 181,021 | ~Bisemanal |
| `crean_inv_virtual_cdt` | 391 | 84,104 | ~Diaria |
| `invesbot` | 389 | 5,214 | ~Diaria |

## Impacto

- Los promedios temporales (`saldo_prom_3m`, `saldo_prom_6m`) no son directamente comparables entre productos.
- Un cliente con observaciones diarias (CDT) tendrá su promedio suavizado de forma diferente a uno con observaciones mensuales (Bolsillos).
- La métrica `meses_activo` (basada en `nunique` de fechas) sobreestima la actividad para productos con observación diaria.

## Mitigación Aplicada

- Los promedios se calculan sobre todas las observaciones disponibles, lo cual pondera más las observaciones frecuentes.
- Para la sustentación: documentar que las comparaciones inter-producto deben interpretarse con esta caveat.

## Mitigación Futura (Producción)

- Resamplear todas las series a frecuencia mensual antes de agregar.
- Calcular `meses_activo` como meses calendario únicos (YYYY-MM), no como fechas únicas.

## Prioridad

**MEDIA** — No bloquea la ejecución pero afecta la precisión de las agregaciones temporales.
