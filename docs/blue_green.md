# Despliegue blue/green del servicio de inferencia

## Idea
Siempre hay dos copias del servicio: **blue** (la versión en producción) y **green** (la versión nueva). El tráfico del túnel público pasa por un proxy inverso que apunta a una sola de las dos. Cambiar de versión es cambiar a cuál apunta el proxy, sin apagar el servicio.

```
Internet → túnel ngrok → proxy (Caddy) → api_blue  (activa)
                                       → api_green (nueva, en pruebas)
```

## Procedimiento de actualización
1. Construir la imagen nueva con una etiqueta de versión (por ejemplo `api:v0.2.0`).
2. Levantar **green** en paralelo, con la versión nueva. **Blue** sigue atendiendo.
3. Esperar a que el `HEALTHCHECK` de green marque `healthy` (consulta `GET /health`).
4. Ejecutar `scripts/smoke_test.ps1` contra green (puerto interno), sin pasar por el túnel.
5. Si pasa, cambiar el proxy para que apunte a green. El cambio es inmediato y no corta conexiones en curso.
6. Dejar **blue encendida** un tiempo (por ejemplo 24 horas) como respaldo.
7. Si green falla en producción, el **rollback** es volver a apuntar el proxy a blue, sin reconstruir nada.
8. Pasado el periodo de observación, apagar blue; green pasa a ser la nueva blue.

## Qué se valida antes de cambiar el tráfico
- `GET /health` responde 200.
- El smoke test pasa completo (autenticación, `/info`, `/predict`, errores 400/401).
- `GET /info` muestra la versión y el modelo esperados.
- Las métricas del modelo nuevo (model card) no son peores que las del anterior.

## Qué se conserva
- La misma URL pública y las mismas credenciales: el profe y la UI no notan el cambio.
- Los registros de predicciones (`logs/predictions.jsonl`) incluyen la versión, para comparar blue y green.

## Limitaciones actuales
- El servicio corre en una sola computadora con Docker Desktop. Si esa máquina se apaga, el servicio no responde, sin importar blue o green.
- El cambio de proxy se hace a mano; no hay automatización de despliegue todavía.