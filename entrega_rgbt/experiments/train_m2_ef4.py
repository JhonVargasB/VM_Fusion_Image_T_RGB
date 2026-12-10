"""M2 · Fusión temprana RGB–térmica.

Entrada: R, G, B, T del dataset C, fusionados antes del Backbone.
La primera convolución conserva los filtros RGB e inicializa T con su promedio.
Backbone y Neck: YOLO11n original. Detect: tres clases en P3, P4 y P5.
"""

from src.train import main


if __name__ == '__main__':
    main('m2_ef4')
