# Arquitectura M6

M6 adapta YOLO11n a una entrada RGB–T de cuatro canales. El cargador conserva el orden **R, G, B, T**, ajusta la imagen a **640 × 640** con relleno y escala los valores de 8 bits a **[0, 1]**. En los aumentos geométricos se aplica la misma transformación a ambos sensores y a las cajas.

```mermaid
flowchart LR
    RGB["RGB · 3 canales"] --> R["Rama RGB hasta P2"]
    IR["IR · 1 canal"] --> T["Rama térmica hasta P2"]
    R --> F["Concatenación y proyección P2"]
    T --> F
    F --> B["Backbone y neck YOLO11n"]
    B --> A["CPCA en P3"]
    A --> D["Cabeza de detección P3, P4 y P5"]
    A --> P["Ruta hacia P4 y P5"]
    P --> D
    D --> O["Fuego y persona · NMS"]
```

La prueba del primer paso comprobó las dos ramas, la concatenación, el gradiente de CPCA y la actualización de sus pesos. El modelo final registró **2.608.970 parámetros antes de fusionar las capas**. [Evidencia del primer paso](resultados/m6_final/first_step.json)

- [Fusión y ramas RGB–T](src/models/mid_fusion.py)
- [Bloque CPCA y ubicación en el grafo](src/models/mid_fusion_cpca.py)
- [Entrenador y selección del checkpoint](experiments/train_m6_reviewed.py)
- [Aumentos RGB–T](src/augment.py) · [Aumentos térmicos](src/thermal_profiles.py)

## Diseños anteriores

| Diseño | Descripción | Código |
|---|---|---|
| M0 | Baseline RGB | [M0](experiments/train_m0_rgb.py) |
| M1 | Baseline térmico | [M1](experiments/train_m1_thermal.py) |
| M2 | Fusión temprana RGB–T de cuatro canales | [M2](experiments/train_m2_ef4.py) |
| M3 | Fusión temprana con ECA | [M3](experiments/train_m3_ef4_eca.py) |
| M4 | Fusión temprana con atención de coordenadas | [M4](experiments/train_m4_ef4_ca.py) |
| M5 | Fusión media por concatenación | [M5](experiments/train_mid_fusion.py) |
| M6 | Fusión media con CPCA | [M6 histórico](experiments/train_mid_fusion_cpca.py) |
| M7 | Variante con CPCA y PPAS | [M7](experiments/train_mid_fusion_ppas.py) |

El diseño de seis canales de las pruebas antiguas concatena RGB con tres copias de la térmica. Sus métricas corresponden al reparto histórico 70/30 con videos compartidos entre entrenamiento y validación. [Curvas históricas de seis canales](resultados/referencia_6_canales/)
