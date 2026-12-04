# Resumen de monitoreo

Log analizado: `docs/evidencia_mlops/logs_simulados.jsonl`. Ventana de referencia: primeros 7 días (marcados con `*`).

```
       dia   n   %DEF   conf   %rev  p50ms  p95ms    PSI  ref
----------  --  -----  -----  -----  -----  -----  -----  ---
2026-01-05  45  11.1%  0.897   6.7%    326    358  0.033    *
2026-01-06  45   8.9%  0.920   6.7%    317    358  0.054    *
2026-01-07  45  13.3%  0.898   4.4%    326    366  0.098    *
2026-01-08  45   8.9%  0.920   2.2%    327    354  0.066    *
2026-01-09  45   8.9%  0.925   4.4%    320    354  0.043    *
2026-01-10  45  13.3%  0.908   6.7%    312    355  0.063    *
2026-01-11  45  13.3%  0.897  11.1%    324    358  0.001    *
2026-01-12  45  28.9%  0.785  13.3%    352    384  2.289
2026-01-13  45  28.9%  0.764  24.4%    358    399  0.746
2026-01-14  45  33.3%  0.776  20.0%    356    395  0.482
2026-01-15  45  33.3%  0.768  24.4%    362    395  0.491
2026-01-16  45  31.1%  0.775  15.6%    357    405  1.133
2026-01-17  45  31.1%  0.776  17.8%    352    393  0.534
2026-01-18  45  28.9%  0.790  13.3%    350    406  0.404
```

Baseline: %DEFECTO 11.1%, %revisión 6.0%, latencia p95 358 ms.

## Alertas

- Día 8 (2026-01-12) ALERTA: PSI 2.29 > 0.2
- Día 8 (2026-01-12) ALERTA: % revisión 13.3% > 2x baseline (6.0%)
- Día 8 (2026-01-12) ALERTA: % DEFECTO 28.9% > 2x baseline (11.1%)
- Día 9 (2026-01-13) ALERTA: PSI 0.75 > 0.2
- Día 9 (2026-01-13) ALERTA: % revisión 24.4% > 2x baseline (6.0%)
- Día 9 (2026-01-13) ALERTA: % DEFECTO 28.9% > 2x baseline (11.1%)
- Día 10 (2026-01-14) ALERTA: PSI 0.48 > 0.2
- Día 10 (2026-01-14) ALERTA: % revisión 20.0% > 2x baseline (6.0%)
- Día 10 (2026-01-14) ALERTA: % DEFECTO 33.3% > 2x baseline (11.1%)
- Día 11 (2026-01-15) ALERTA: PSI 0.49 > 0.2
- Día 11 (2026-01-15) ALERTA: % revisión 24.4% > 2x baseline (6.0%)
- Día 11 (2026-01-15) ALERTA: % DEFECTO 33.3% > 2x baseline (11.1%)
- Día 12 (2026-01-16) ALERTA: PSI 1.13 > 0.2
- Día 12 (2026-01-16) ALERTA: % revisión 15.6% > 2x baseline (6.0%)
- Día 12 (2026-01-16) ALERTA: % DEFECTO 31.1% > 2x baseline (11.1%)
- Día 13 (2026-01-17) ALERTA: PSI 0.53 > 0.2
- Día 13 (2026-01-17) ALERTA: % revisión 17.8% > 2x baseline (6.0%)
- Día 13 (2026-01-17) ALERTA: % DEFECTO 31.1% > 2x baseline (11.1%)
- Día 14 (2026-01-18) ALERTA: PSI 0.40 > 0.2
- Día 14 (2026-01-18) ALERTA: % revisión 13.3% > 2x baseline (6.0%)
- Día 14 (2026-01-18) ALERTA: % DEFECTO 28.9% > 2x baseline (11.1%)
