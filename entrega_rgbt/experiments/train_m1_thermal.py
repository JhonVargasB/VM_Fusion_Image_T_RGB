"""M1 · Referencia térmica.

Entrada: T del dataset B. Su filtro inicial es el promedio de los filtros RGB.
Backbone y Neck: YOLO11n original. Detect: tres clases en P3, P4 y P5.
"""

from src.train import main


if __name__ == '__main__':
    main('m1_thermal')
