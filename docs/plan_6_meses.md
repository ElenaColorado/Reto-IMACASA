# Plan de desarrollo a 6 meses · Estación PC12 (Inyectado)

## Hoja de ruta
| Mes | Fase | Entregables | Criterio de salida |
|---|---|---|---|
| 1 | Levantamiento + prototipo de cabina | Defectos y tolerancias acordados con QA, cabina armada, protocolo de captura | Cabina captura con luz repetible |
| 2 | Captura y etiquetado | Dataset v1 según la tabla de datos (sección 8), guía de etiquetado, versionado con DVC | Dataset v1 con split por machete |
| 3 | Modelo v1 + validación offline | Modelo que pasa la compuerta en el golden set; comparación contra QA humano | Recall de DEFECTO ≥ 0.95 en golden set |
| 4 | Piloto en sombra en PC12 | El sistema sugiere y QA decide; monitoreo activo | Un mes de métricas reales |
| 5 | Ajuste + extensión a PC08/PC10 | Reentrenamiento con datos del piloto; réplica del contenedor por estación | PC08 y PC10 en sombra |
| 6 | Producción asistida + traspaso | KPIs acordados, manual de operación, capacitación, traspaso a IT de IMACASA | Firma de aceptación de IMACASA |

## Hardware (rangos de referencia, por confirmar con cotización)
| Componente | Especificación | Rango (USD) | Fuente |
|---|---|---|---|
| Cómputo edge | Jetson Orin Nano Super 8 GB (alternativa: mini PC con CPU moderna) | 249 – 720 | NVIDIA lista $249 (blogs.nvidia.com); listados de Newegg hasta ~$719 por reventa |
| Cámara industrial | Global shutter ≥ 5 MP, USB3 o GigE | Por cotizar | Pedir a 2 proveedores (ej. Basler, FLIR) |
| Lente | Según el campo visual (largo del machete) | Por cotizar | Con el proveedor de la cámara |
| Iluminación | Domo/aro difuso + barras rasantes | Por cotizar | Proveedor de iluminación industrial |
| Cabina con cuna | Estructura, paredes mate, cuna con tope y regla | Por cotizar | Fabricación local |
| Pedal y pantalla | Pedal USB, monitor o tablet | Por cotizar | Retail |

Los precios de la Jetson varían mucho según el vendedor. Lo demás no se estima sin cotización: se cotiza con al menos 2 proveedores.

## Qué necesitamos de IMACASA
Acceso a la línea y a QA (horas por semana), piezas defectuosas de muestra por tipo, tasa de defecto histórica (la necesita la tabla de datos), tolerancias dimensionales oficiales, red y corriente en la estación, un responsable técnico y validación de criterios OK/DEFECTO.

## Riesgos
| Riesgo | Prob. | Impacto | Mitigación |
|---|---|---|---|
| Pocos defectos reales | Alta | Alto | Captura prolongada, aumentación, modelo de anomalías |
| Variación de luz | Media | Alto | Cabina cerrada con luz controlada |
| Cambio de modelo de machete | Media | Medio | Reentrenamiento + monitoreo de drift |
| Resistencia del operario | Media | Medio | UI simple, capacitación, modo sombra |
| Caída de red | Baja | Medio | Inferencia en edge, logs en cola |
| Un solo equipo ejecuta el servicio | Media | Alto | Blue/green y segundo nodo (ver `blue_green.md`) |
| Cambios en dimensiones fuera de especificación | Media | Medio | Es metrología, no visión: medir contra escala calibrada |

## Infraestructura y refinamiento
- **Inferencia en edge:** Docker en el nodo de la estación (CPU o GPU Jetson, 8 GB de RAM). Baja latencia y funciona sin red.
- **Central:** almacenamiento de logs, DVC, MLflow y monitoreo, con `station` en cada registro.
- **Visión (con Elena):** más datos por defecto, pasar de modo a a b con cajas, vista de detalle del borde para el desbarbado.
- **MLOps (con David):** CI en cada push, champion/challenger con rollback, alertas de drift (PSI > 0.2).
