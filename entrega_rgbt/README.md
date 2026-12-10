# Detección RGB–T de fuego y personas

Entrega del proyecto de Visión de Máquina. El modelo principal es **M6**, basado en YOLO11n con fusión media RGB–térmica y atención CPCA. La demostración lee los MP4 del video 5, registra la térmica con una homografía fija y abre una ventana local con las detecciones.

- [Arquitectura y flujo de inferencia](ARQUITECTURA.md)
- [Particiones y etiquetas derivadas](datos/particiones/)
- [Resultados, curvas y tiempos](resultados/README.md)
- [Checkpoint principal](modelos/m6_final.pt)
- [Diseños y corridas anteriores](resultados/experimentos_anteriores/)

## Entorno

Se verificó con Python 3.10, PyTorch 2.12.0+cu130, Ultralytics 8.4.60 y una GTX 1650. Instala PyTorch y torchvision con soporte CUDA adecuado a tu equipo, y las demás dependencias en el mismo entorno.

```bash
pip install -r requirements.txt
```

Ejecuta los siguientes comandos desde esta carpeta. Los MP4 y las imágenes originales se leen desde tu copia local. `RGBT_DATA_ROOT` debe apuntar al directorio que contiene `RGBT-3M`, `Datasets` y `videos`.

## Demo local y latencia

```bash
export RGBT_DATA_ROOT=/ruta/al/dataset
python -m experiments.live_video5 --local --weights modelos/m6_final.pt --device 0 --step 3
```

Pulsa **Q** o **Esc** para salir. Usa `--start 30` para comenzar en el segundo 30. El script admite `--rgb`, `--thermal` y `--matrix` para cambiar las entradas. Esta demo usa los MP4 grabados y mide el procesamiento en la laptop.

```bash
python -m experiments.live_video5 --benchmark --weights modelos/m6_final.pt \
  --device 0 --start 30 --step 3 --frames 60 --metrics salidas/latencia.json
```

## Preparar datos y entrenar

Los manifiestos congelan los ID, las rutas relativas, las cajas revisadas, los hashes de entrada y las correcciones geométricas. La térmica de FLAME2-DT debe estar disponible en su conversión a gris de 8 bits, con subcarpetas por secuencia. [Método de conversión](datos/flame2_dt_thermal.txt) · [Script de recuperación](scripts/recover_flame2_thermal.py)

```bash
python -m scripts.preparar_datos final \
  --data-root "$RGBT_DATA_ROOT" \
  --flame-thermal /ruta/al/derivado/flame2_dt_thermal/png \
  --output salidas/datos_final
```

El derivado de entrenamiento contiene **419 pares** y conserva **1.623 pares del video 1 en validación**. Usa `sin-video3` para generar el protocolo de **303 pares de entrenamiento** con el video 3 reservado. Las clases YOLO en ambas vistas son **0 fuego** y **1 persona**.

```bash
python -m experiments.train_m6_reviewed \
  --dataset salidas/datos_final/dataset.yaml --profile aug \
  --fresh-coco --weights /ruta/yolo11n.pt --device 0 --smoke

python -m experiments.train_m6_reviewed \
  --dataset salidas/datos_final/dataset.yaml --profile aug \
  --fresh-coco --weights /ruta/yolo11n.pt --epochs 10 --device 0
```

Cada entrenamiento guarda un checkpoint por época. La selección para dos clases usa el mAP50–95 de fuego y persona en el video 1. Los pesos y las métricas ya publicados describen la corrida histórica de 422 pares.

## Evaluación

```bash
python -m scripts.preparar_datos video5 \
  --data-root "$RGBT_DATA_ROOT" --output salidas/datos_video5
python -m experiments.evaluar_entrega \
  --data salidas/datos_video5/dataset.yaml --split test \
  --weights modelos/m6_final.pt --scope fotogramas_excluidos \
  --output salidas/evaluacion_video5 --device 0
```

Para evaluar el video 3, usa el protocolo `video3` al preparar los datos y declara si el checkpoint vio esa secuencia durante el entrenamiento. El modelo principal sí vio ese video. Consulta el alcance de las evaluaciones archivadas en [Resultados](resultados/README.md).

La comparación de inferencia por recortes está en `experiments/eval_m6_tiles.py` y usa el checkpoint de la corrida histórica de tres clases. Sus resultados archivados se mantienen separados de los de M6 final.
