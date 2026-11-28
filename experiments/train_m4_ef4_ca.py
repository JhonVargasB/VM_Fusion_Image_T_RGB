"""M4 · YOLO11n-EF de cuatro canales con Coordinate Attention.

Entrada: R, G, B, T. Conserva la transferencia de pesos de M2.
Neck: un Coordinate Attention después de C3k2 en P3.
La salida alimenta Detect y la ruta a P4. La cabeza conserva tres clases y escalas.
"""

from src.train import main


if __name__ == '__main__':
    main('m4_ef4_ca', attention='coordinate_attention')
