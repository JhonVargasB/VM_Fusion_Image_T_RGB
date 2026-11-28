"""M3 · YOLO11n-EF de cuatro canales con ECA.

Entrada: R, G, B, T. Conserva la transferencia de pesos de M2.
Neck: un ECA después de C3k2 en P3. La salida alimenta Detect y la ruta a P4.
Cabeza: tres clases en P3, P4 y P5.
"""

from src.train import main


if __name__ == '__main__':
    main('m3_ef4_eca', attention='eca')
