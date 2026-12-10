# M6 — Implementación y reproducción

[Inicio](../README.md) · [Arquitectura](ARQUITECTURA.md) · [Resultados](resultados/README.md) · [Sustentación](PRESENTACION.md)

Modelo final: [m6_final.pt](modelos/m6_final.pt). Detecta fuego (ID 0) y persona (ID 1). La entrada es RGB más una banda térmica de 8 bits.

## Organización

| Ruta | Contenido |
|---|---|
| `modelos/` | Checkpoint final |
| `resultados/` | Métricas, curvas y latencia del modelo final |
| `datos/` | Manifiestos y protocolo de anotación |
| `configuracion/` | Homografía de la demostración |
| `experiments/` | Entrenamiento final, evaluación, demo y módulos auxiliares |
| `src/` | Implementación y dependencias del modelo |
| `scripts/` | Preparación de datos |

Los experimentos no necesarios para la entrega están en la [rama de archivo](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt). Se mantienen los módulos auxiliares importados por el entrenamiento y el checkpoint.

## Entorno y datos

Entorno histórico: Python 3.10, PyTorch 2.12.0+cu130, Ultralytics 8.4.60, GTX 1650. Instala PyTorch y torchvision compatibles con tu equipo y ejecuta:

```bash
pip install -r requirements.txt
export RGBT_DATA_ROOT=/ruta/al/dataset
```

La ruta debe contener `RGBT-3M`, `Datasets` y `videos`. Las imágenes y MP4 originales no se incluyen. Ejecuta los comandos desde `entrega_rgbt/`.

## Demostración y medición

```bash
python -m experiments.live_video5 --local --weights modelos/m6_final.pt --device 0 --step 3
```

Q o Esc cierra la ventana. `--start 30` inicia en el segundo 30. Se pueden indicar `--rgb`, `--thermal` y `--matrix` para cambiar las entradas.

```bash
python -m experiments.live_video5 --benchmark --weights modelos/m6_final.pt \
  --device 0 --start 30 --step 3 --frames 60 --metrics salidas/latencia.json
```

## Preparación y entrenamiento

[Script ejecutable del entrenamiento M6](entrenar_m6.py). El archivo contiene la carga RGB–T, los aumentos, la arquitectura y el entrenamiento de 10 épocas. Guarda los pesos de cada época y evalúa el mejor checkpoint en entrenamiento y validación. Si el test está preparado en `salidas/datos_video5/dataset.yaml`, genera también `evaluacion_test.json`.

La térmica FLAME2-DT debe estar convertida a gris de 8 bits, organizada por secuencias. Véase [conversión](datos/flame2_dt_thermal.txt) y [script](scripts/recover_flame2_thermal.py). Los manifiestos conservan IDs, rutas, cajas, hashes y correcciones geométricas.

```bash
python -m scripts.preparar_datos final \
  --data-root "$RGBT_DATA_ROOT" \
  --flame-thermal /ruta/al/derivado/flame2_dt_thermal/png \
  --output salidas/datos_final

cp /ruta/yolo11n.pt yolo11n.pt
python entrenar_m6.py
```

El manifiesto publicado contiene 419 pares de entrenamiento y 1.623 de validación (video 1). El checkpoint entregado procede de la corrida histórica con 422 pares; por tanto, no se garantiza una reproducción idéntica de sus pesos o métricas. Se seleccionó la época 8 por mAP50–95 de las dos clases en validación. Los detalles de la corrida se encuentran en [stage.json](resultados/m6_final/stage.json).

## Evaluación de fotogramas revisados

```bash
python -m scripts.preparar_datos video5 \
  --data-root "$RGBT_DATA_ROOT" --output salidas/datos_video5
python -m experiments.evaluar_entrega \
  --data salidas/datos_video5/dataset.yaml --split test \
  --weights modelos/m6_final.pt --scope fotogramas_excluidos \
  --output salidas/evaluacion_video5 --device 0
```

Esta evaluación usa los 159 fotogramas revisados disponibles y excluye los tres empleados para entrenar. No es una prueba por secuencia independiente. Para los resultados y sus límites, consulta [Resultados](resultados/README.md).
