# Arquitectura final M6

[Inicio](../README.md) · [Resultados](resultados/README.md)

M6 adapta YOLO11n para procesar imágenes visibles y térmicas con fusión intermedia. La entrada se organiza en R, G, B, T, se ajusta a 640 × 640 con relleno y se normaliza a [0, 1]. Los aumentos geométricos mantienen la correspondencia de ambas modalidades y sus cajas.

```mermaid
flowchart LR
    RGB["RGB · 3 canales"] --> R["Rama RGB hasta P2"]
    IR["Térmica · 1 canal"] --> T["Rama térmica hasta P2"]
    R --> F["Concatenación y proyección P2"]
    T --> F
    F --> B["Backbone compartido YOLO11n"]
    B --> A["CPCA en P3"]
    A --> N["Backbone restante y neck"]
    N --> D["Detección P3, P4 y P5"]
    D --> O["Fuego y persona · NMS"]
```

| Componente | Función |
|---|---|
| Dos ramas iniciales | Extraer características visibles y térmicas por separado |
| Concatenación y proyección P2 | Combinar características de ambas modalidades |
| CPCA en P3 | Ponderar características por canal y posición espacial |
| Neck y cabeza de detección | Integrar escalas y predecir cajas y clases |

**2.608.970 parámetros** antes de fusionar capas para inferencia. La prueba del primer paso verificó gradientes y actualización de pesos de ambas ramas y CPCA ([registro](resultados/m6_final/first_step.json)).

Implementación: [fusión](src/models/mid_fusion.py) · [CPCA](src/models/mid_fusion_cpca.py) · [entrenamiento](experiments/train_m6_reviewed.py) · [aumentos](src/augment.py).

[Código comentado del flujo principal](flujo_m6.py)

## Evolución del diseño

Se exploraron las variantes M0 (RGB), M1 (térmica), M2 (fusión temprana), M3 (ECA), M4 (Coordinate Attention), M5 (fusión intermedia), M6 (CPCA) y M7 (CPCA + PPAS). M6 es el modelo elegido para la entrega; los resultados exploratorios no constituyen una ablación controlada bajo un único protocolo.

La implementación de CPCA se inspira en el trabajo de Zhang, Rui y Song, *Remote Sensing* 17(15), 2593 (2025), DOI: [10.3390/rs17152593](https://doi.org/10.3390/rs17152593). El artículo emplea una arquitectura de fusión distinta y añade PPAS. Las variantes anteriores se conservan en el [archivo](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt).
