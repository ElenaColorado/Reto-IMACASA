# Flujo de operación en la estación PC12

```mermaid
flowchart LR
  A[QA coloca el machete en la cuna] --> B[Pisa el pedal: captura]
  B --> C[Nodo edge: POST /predict]
  C --> D{Veredicto}
  D -->|OK| E[La pieza sigue]
  D -->|DEFECTO| F[Se aparta]
  D -->|Duda 0.4-0.6| G[Revisión manual]
  F --> H[QA confirma o corrige]
  G --> H
  H --> I[Etiqueta vuelve al dataset]
  I --> J[Reentrenamiento: challenger vs champion]
```

- **Quién y dónde:** operario de QA de Inyectado, al final de la estación PC12.
- **Tiempo objetivo por pieza:** por medir en el piloto (la inferencia del servicio ya se reporta en `inference_ms`).
- **Si falla la red:** la inferencia es local (edge) y los logs quedan en cola hasta recuperar conexión.
