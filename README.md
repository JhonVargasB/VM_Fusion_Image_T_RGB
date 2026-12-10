# Detección de incendios mediante visión RGB–T

**M6 · YOLO11n con fusión intermedia y atención CPCA**

Proyecto de Visión de Máquina — Universidad Nacional de Colombia.

Jhon Yunior Vargas Basurco · Luis Angel Peña Diaz · Helsvin Irvin Ttito Huayllaro

El sistema combina imágenes visibles y térmicas para localizar fuego y personas. Utiliza dos ramas iniciales, fusiona sus características y ejecuta la detección sobre videos registrados geométricamente.

| Modelo final | Resultado |
|---|---:|
| Canales de entrada | 4 (RGB + T) |
| Parámetros | 2,61 millones |
| AP50 de fuego, validación revisada (video 1, 150 pares) | 38,78 % |
| AP50 de fuego, prueba ampliada (video 5, 180 pares) | 63,68 % |
| AP50 de persona, prueba ampliada (video 5, 180 pares) | 36,84 % |
| Inferencia en GTX 1650 | 9,91 ms |
| Procesamiento completo | 28,96 ms/par (34,5 pares/s) |

La evaluación del video 5 corresponde a fotogramas no usados para entrenar, pero de una secuencia parcialmente vista. No equivale a una prueba en un incendio completamente nuevo. Las métricas de latencia corresponden a videos grabados en una laptop, no a un UAV.

## Explorar el proyecto

- [Arquitectura M6](entrega_rgbt/ARQUITECTURA.md)
- [Evaluación final y gráficas](entrega_rgbt/resultados/evaluacion_final/README.md)
- [Resultados de referencia y latencia](entrega_rgbt/resultados/README.md)
- [Tres experimentos comparados en entrenamiento, validación y prueba](entrega_rgbt/resultados/comparacion_tres_experimentos.md)
- [Resultados de los experimentos anteriores](entrega_rgbt/resultados/experimentos_anteriores/README.md)
- [Modelo entrenado (.pt)](entrega_rgbt/modelos/m6_final.pt)
- [Demostración y reproducción](entrega_rgbt/README.md)
- [Guion de sustentación](entrega_rgbt/PRESENTACION.md)

## Ejecutar la demostración

```bash
git clone https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB.git
cd VM_Fusion_Image_T_RGB/entrega_rgbt
pip install -r requirements.txt
export RGBT_DATA_ROOT=/ruta/al/dataset
python -m experiments.live_video5 --local --weights modelos/m6_final.pt --device 0 --step 3
```

Requiere los videos originales y un entorno PyTorch compatible. Consulta las [instrucciones completas](entrega_rgbt/README.md).

<details>
<summary>Historial de desarrollo</summary>

Los experimentos exploratorios, variantes anteriores, pruebas y evaluaciones con anotaciones sustituidas se conservan en la [rama archivo-desarrollo](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt). No se mezclan con los resultados del checkpoint final.

</details>
