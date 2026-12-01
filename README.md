# Dataset RGB–Térmico RGBT-3M

## Transferencia multidataset con M2

La fase de transferencia usa una preparación independiente, con 8.837 pares
de los videos 2/3/4/5/8/10 en entrenamiento y 1.623 pares del video 1 en
validación. El video 9 se reserva para la prueba final. Los comandos de M0–M4
descritos más abajo siguen usando el reparto histórico.

Ejecuta la preparación y la prueba corta desde `Proyecto_VM` con el
entorno `ia`, las fuentes auditadas y los derivados de FLAME2-DT e IGNITE.

```bash
conda activate ia
python -m experiments.train_transfer --prepare
python -m experiments.train_transfer --smoke --device 0
```

La prueba corta comprueba las seis estrategias a 640 × 640 con cuatro
imágenes de entrenamiento y cuatro de validación por dataset. Hace un
paso del optimizador por etapa distinta, guarda el checkpoint y lo
recarga para una pasada por el validador. Usar `--device cpu` para
comprobar el funcionamiento cuando CUDA no esté accesible.

| Estrategia | Etapas entre la inicialización COCO y RGBT-3M |
|---|---|
| P0 | Ajuste directo |
| P1 | D-Fire |
| P2 | FLAME2-DT |
| P3 | D-Fire → FLAME2-DT |
| P4 | IGNITE |
| P5 | D-Fire → FLAME2-DT → IGNITE |

```bash
python -m experiments.train_transfer --train --strategy p0
python -m experiments.train_transfer --train --strategy p1
python -m experiments.train_transfer --train --strategy p2
python -m experiments.train_transfer --train --strategy p3
python -m experiments.train_transfer --train --strategy p4
python -m experiments.train_transfer --train --strategy p5
```

Lanzar cada comando por separado. Por defecto se usan los pesos locales
`yolo11n.pt`, CUDA 0, 10 épocas por etapa auxiliar y 50 para RGBT-3M.
`configs/pretraining/stages.yaml` centraliza las épocas, LR y aumentos.
También se pueden pasar `--epochs ETAPA=N`, `--lr ETAPA=LR` y
`--augmentation ETAPA=PERFIL` varias veces. Los nombres de etapa son
`dfire`, `flame2_dt`, `ignite` y `rgbt3m`. Mantener el mismo ajuste
final, dispositivo y perfil de aumentos en las seis corridas.
`--train-metrics-every N` habilita la evaluación de train cada N épocas
del ajuste final, con el costo de una pasada extra por sus 8.837 pares.

Para continuar una corrida interrumpida, reemplaza `--train` por
`--resume` y conserva estrategia, pesos y opciones.

```bash
python -m experiments.train_transfer --resume --strategy p3
```

Se recupera la última época guardada, con sus parámetros vivos, EMA y
optimizador FP32. Si aún no se había guardado una época, la etapa vuelve
a empezar desde su inicialización y conserva la carpeta del intento anterior.
`--run-id` permite nombrar otro plan sin reutilizar el nombre de una
corrida existente. Las etapas auxiliares completas se reutilizan cuando
coinciden el checkpoint de entrada, el dataset, el código, el entorno y los
ajustes. Se transfiere el EMA de su última época, sin elegirlo por métricas
auxiliares. Cada dataset auxiliar reserva cuatro imágenes para una sonda
de funcionamiento procedente de la misma fuente.

Las corridas finales quedan en `runs/transfer/m2_p*/train_*/`. Guardan
`results.csv`, `validation_summary.json`, curvas P–R, matrices de confusión,
errores por imagen, recall de fuego por tamaño, ejemplos visuales y el
presupuesto por etapa. El tamaño de fuego usa el área relativa en la
imagen original, con cortes de 0,1 % y 1 %. El conteo de errores usa
confianza 0,25 e IoU 0,50. Estos comandos comparan las corridas terminadas
y ejecutan el benchmark por separado.

```bash
python -m experiments.train_transfer --compare
python -m src.plot_curves runs/transfer/m2_p*/train_*/results.csv --output-dir reports/transfer/curvas
python -m experiments.train_transfer --benchmark /ruta/a/corrida_final --device 0
```

El benchmark usa el mismo video 1, batch 1, FP32, 100 imágenes de
calentamiento y 500 mediciones separadas en preparación, red y
posprocesamiento. Genera `efficiency.json` para la comparación.

D-Fire utiliza ambas carpetas publicadas como fuente auxiliar, con recorte
de cajas fuera de la imagen y descarte de las degeneradas. FLAME2-DT usa
los PNG de Rainbow 1 y un registro por caja de su origen RGB o térmico.
IGNITE conserva la definición de foco caliente candidato y excluye las
máscaras vacías. Se comparan los modelos solo después del ajuste sobre
RGBT-3M y se registran épocas, muestras, actualizaciones y tiempo por etapa.

## Experimentos de fusión media RGB–T

Estos experimentos leen el reparto de transferencia de RGBT-3M. M5 concatena
las dos ramas en P2. M6 añade CPCA en P3 y M7 añade PPAS en P2, con CPCA en P3.
El piloto de recortes usa M5 y recorta pares sincronizados durante el
entrenamiento. La validación de ese piloto usa fotogramas completos.

```bash
conda activate ia
python -m experiments.train_mid_fusion --epochs 10 --device 0
python -m experiments.train_mid_fusion --fire-person --epochs 10 --device 0
python -m experiments.train_mid_fusion_cpca --epochs 30 --device 0 --save-all
python -m experiments.train_mid_fusion_ppas --epochs 10 --device 0 --save-all
python -m experiments.train_mid_fusion_crops --epochs 10 --device 0
```

Ejecuta una corrida a la vez. Omitir `--epochs` activa una comprobación
de un paso. Las corridas guardan su configuración, métricas y pesos
en `runs/`. Con `--save-all`, M6 y M7 conservan cada checkpoint de época.
El piloto de recortes permite seleccionar videos completos de validación
con `--val-videos 1 2`. Usar `--crop-fraction 0` con esos mismos videos
da el control de fotogramas completos con el mismo presupuesto.

Los resultados y el protocolo de comparación están en el [índice de reportes](reports/README.md).

## Desarrollo y comprobación de datos

`VM_Project.ipynb` es el punto de partida del desarrollo experimental: objetivos,
comparación de modelos, CUDA, preparación derivada y prueba de carga multicanal.
Los scripts M0–M4 construyen y entrenan YOLO11n con los mismos datos preparados.

## Experimentos por variante

Cada variante tiene un YAML en `configs/models/` y un script independiente en
`experiments/`. Los scripts usan `src/train.py` y guardan un registro por corrida
en `runs/<variante>/`. Las comparaciones irán en `reports/`.

| Variante | Script |
|---|---|
| M0 · RGB | `experiments/train_m0_rgb.py` |
| M1 · Térmico | `experiments/train_m1_thermal.py` |
| M2 · Fusión temprana de cuatro canales | `experiments/train_m2_ef4.py` |
| M3 · Fusión de cuatro canales + ECA en P3 | `experiments/train_m3_ef4_eca.py` |
| M4 · Fusión de cuatro canales + Coordinate Attention en P3 | `experiments/train_m4_ef4_ca.py` |

Desde `Proyecto_VM`, con el entorno `ia` y el dataset derivado disponible:

```bash
python -m experiments.train_m2_ef4
```

M0–M4 ejecutan por defecto una prueba de **un solo paso del optimizador** con
pesos preentrenados locales. Puedes indicar su ruta con `--weights`. Si omites
esa opción, el script busca `yolo11n.pt` en el proyecto y en tu carpeta personal.
M0–M4 requieren CUDA y usan la GPU 0 por defecto. Si PyTorch no tiene acceso
a CUDA o a la GPU indicada con `--device`, el script muestra un aviso y se detiene.

El entrenador registra en `runs/<variante>/smoke_test_*/first_step.json` la
procedencia de los lotes, la arquitectura efectiva, la inicialización, la
pérdida y el cambio de pesos. Los modelos conservan el Backbone y las rutas del
Neck de YOLO11n y detectan humo, fuego y personas en P3/8, P4/16 y P5/32. M0 copia los
filtros RGB, M1 usa su media para T y M2 añade esa media como cuarto canal.
M3 y M4 heredan la inicialización de M2 desde los mismos pesos RGB. Cada variante
aplica un módulo distinto después del C3k2 de P3. Su prueba verifica la ejecución,
la forma, las conexiones de salida y que el optimizador actualice sus parámetros.

Indicar `--epochs N` activa el entrenamiento durante N épocas, con la misma
comprobación en el primer paso y validación sobre el video 1. La configuración
común inicial usa SGD en FP32, LR 0,001, momentum 0,937, decay 0,0005, semilla 42
y lotes de dos imágenes de 640 × 640.

### M2 con aumentos moderados

```bash
python -m experiments.train_m2_ef4 --epochs 10 --batch 2 --device 0 --augmentation rgbt-moderate --train-metrics-every 1
```

El perfil conserva el volteo horizontal y añade en entrenamiento una escala
de 0,90 a 1,15 y desplazamientos de hasta el 5 % por eje. La geometría se
comparte entre RGB, térmica y cajas. El contraste de 0,85 a 1,15 y el brillo
de ±20 niveles se aplican al RGB. La corrida queda en `runs/m2_ef4/` con el sufijo
`_rgbt_moderate` y su configuración se registra en `first_step.json`.
La evaluación de train y la validación se hacen sin aumentos.

### Métricas y tiempo de entrenamiento

Cada entrenamiento guarda `results.csv` en su carpeta de corrida. Allí quedan
las pérdidas, la precisión, el recall, mAP50, mAP50–95 y el tiempo acumulado en
segundos por época. Al terminar, `validation_summary.json` registra la validación
de `weights/best.pt` sobre el video 1. Incluye precisión, recall, F1, AP50 y
AP50–95 por clase, junto con el número de imágenes e instancias por clase.
Distingue el tiempo acumulado de las épocas del tiempo total del entrenador,
que también incluye su preparación y la validación final de `best.pt`.

Para medir también precisión, recall y mAP en entrenamiento, pasa
`--train-metrics-every 1` al iniciar una corrida con `--epochs`. El entrenador
evalúa los pares de entrenamiento sin aumentos con los mismos pesos EMA que
usa para validar esa época. Los resultados y el tiempo de esa pasada se
guardan en `train_metrics.csv`. Usa `--train-metrics-every 5` para medir cada
cinco épocas. La opción viene desactivada porque requiere una pasada extra.
`python -m src.plot_curves` lee ese CSV cuando está disponible y superpone ambas curvas.

Para comparar corridas terminadas, ejecuta `python -m src.evaluate` desde
`Proyecto_VM`. Muestra una tabla y exporta `reports/validation_comparison.csv`
y `reports/validation_by_class.csv`.

## Preparación para entrenamiento

`datos.py` implementa la preparación y el cargador de pares. El notebook usa
`artifacts/prepared_by_video/`, configurado en `configs/split_by_video.json`.

| Partición | Videos | Pares | Proporción de desarrollo |
|---|---|---:|---:|
| Entrenamiento | 3, 4, 5, 10 | 7.542 | 72,1 % |
| Validación | 1 | 1.623 | 15,5 % |
| Test de desarrollo | 2, 8 | 1.295 | 12,4 % |
| Prueba final reservada | 9 | 760 | — |

La división se hace por videos completos. Los tres conjuntos de desarrollo
contienen las tres clases. RGB, IR y etiquetas permanecen juntos, y A/B/C/D
comparten las mismas muestras. Validación se usa para seleccionar modelos y
ajustes. El test de desarrollo se usa con la configuración ya fijada. La
prueba final se hará aparte con los MP4 del video 9, una vez fijados también
los ajustes de inferencia, seguimiento y alertas. Los videos 6 y 7 se conservan
como MP4 originales. La preparación aleatoria 80/20 queda como antecedente.

La versión derivada conserva enlaces a las imágenes y copia solo etiquetas. Se
elimina una caja de fuego de área cero y una anotación repetida de persona,
registradas en `preparation.json`. `pairs.json` conserva las rutas de origen.
Los mapeos explícitos en A/B/C/D.yaml sustituyen los classes.txt inconsistentes.
La versión de desarrollo original y el holdout permanecen intactos.

Los lotes se cargan como uint8; Ultralytics convierte a float y divide por 255
una sola vez. No se usa normalización ImageNet ni min–max por imagen. Los pares
comparten resize, padding a 640×640 y flip horizontal (solo train). No se guardan
copias de cuatro/seis canales ni se precarga todo en RAM.

**Usar los scripts de experimentos para entrenar y validar con los YAML
generados.** El entrenador común deriva de `FusionTrainer` y usa el cargador
adaptado de ambas modalidades. La evaluación independiente del test y la prueba
final en video se implementarán aparte.

El entorno `ia` probado tiene PyTorch 2.12.0+cu130 y Ultralytics 8.4.60. Se
verificó una operación CUDA en la GTX 1650, batches de 1/3/4/6 canales y su
normalización. Una sesión restringida puede no acceder al dispositivo.

Pruebas sintéticas de geometría y limpieza:

```bash
python -m unittest test_datos -v
```

La auditoría previa está separada en `comprobacion.py`. Revisa inventario,
aislamiento de video9, etiquetas YOLO, distribuciones, imágenes y redundancia
térmica, y construye ejemplos de entradas de 1/3/4/6 canales.

```bash
python comprobacion.py
# Opcional: mostrar también las figuras en pantalla
python comprobacion.py --show
```

Requiere numpy, Pillow y matplotlib. No necesita GPU. `RGBT_DATA_ROOT` permite
cambiar la ubicación del dataset. Guarda el manifiesto, resumen y figuras en
`artifacts/preparation/` (excluido de Git), sin modificar los datos originales.
No hace falta repetir esta auditoría para cada sesión del notebook. La versión
derivada aplica la limpieza documentada y el split configurado antes de entrenar.

## Rutas

- Dataset procesado: `/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset/RGBT-3M`
- Videos originales: `/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset/videos`
- Prueba final: `/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset/holdout_video9`

## Estado actual: video9 reservado

El 13 de noviembre de 2026 se separó video9 como prueba final independiente.
Sus 760 pares RGB–IR, 760 etiquetas por variante y los dos MP4 están en
`holdout_video9/`. Se unificaron 532 pares de train y 228 de test conservando
los nombres. No deben utilizarse para entrenamiento, validación de desarrollo,
selección de modelos ni ajuste de seguimiento o alertas.

| Conjunto actual | Pares RGB–IR |
|---|---:|
| RGBT-3M: train heredado | 7.322 |
| RGBT-3M: test heredado | 3.138 |
| Total disponible para desarrollo | 10.460 |
| holdout_video9: prueba final | 760 |
| Total conservado | 11.220 |

En `videos/` quedan 18 MP4 (9 pares). Los dos originales de video9 están en
`holdout_video9/videos/`. La separación heredada train/test de los siete videos
procesados restantes aún mezcla secuencias. La preparación derivada descrita
arriba sustituye esa división para el entrenamiento del proyecto.
El paper llama validación al split almacenado como test.

Estructura de la reserva:

```text
holdout_video9/
├── videos/
├── rgb/
├── ir/
├── labels_all/
├── labels_no_smoke/
├── manifest.csv
├── verification.json
└── README.md
```

`manifest.csv` registra las rutas anteriores y nuevas, tamaño e inode de cada
archivo movido; permite reconstruir la separación anterior. La verificación
confirmó tamaños e inodes conservados y correspondencia de los 760 nombres
entre RGB, IR y las dos variantes de etiquetas.

Objetos del holdout: 10 smoke, 760 fire y 1.520 person. La escasa representación
de humo limita las conclusiones de esa clase en la prueba final.

La documentación detallada de la reserva está en `HOLDOUT_VIDEO9.md` en el
proyecto y en `holdout_video9/README.md` junto a los datos. Las cifras de las
secciones siguientes describen el inventario ORIGINAL, anterior a esta reserva.

## Estructura

```text
RGBT-3M/
├── rgb/
│   ├── train/             # Imágenes RGB para entrenamiento
│   └── test/              # Imágenes RGB para evaluación
├── ir/
│   ├── train/             # Imágenes térmicas/IR para entrenamiento
│   └── test/              # Imágenes térmicas/IR para evaluación
├── labels_all/
│   ├── train/             # Etiquetas YOLO: smoke, fire y person
│   └── test/
└── labels_no_smoke/
    ├── train/             # Etiquetas YOLO: fire y person
    └── test/
```

Cada muestra tiene el mismo nombre base en `rgb`, `ir` y las carpetas de
etiquetas. Por ejemplo:

```text
rgb/train/video3_frame_01904.jpg
ir/train/video3_frame_01904.jpg
labels_all/train/video3_frame_01904.txt
```

Las imágenes son JPG de 640 × 480 píxeles. `rgb` contiene imágenes del
espectro visible e `ir` contiene imágenes térmicas/infrarrojas.

## Inventario original (antes de reservar video9)

| Elemento | Train | Test | Total |
|---|---:|---:|---:|
| Pares RGB–IR | 7.854 | 3.366 | 11.220 |
| Imágenes RGB | 7.854 | 3.366 | 11.220 |
| Imágenes IR | 7.854 | 3.366 | 11.220 |
| Total de imágenes | 15.708 | 6.732 | 22.440 |

La división original es 70 % para entrenamiento y 30 % para validación. El dataset
procesado ocupa aproximadamente 2,20 GiB.

### Imágenes por video

| Video | Train | Test | Total |
|---|---:|---:|---:|
| video1 | 1.137 | 486 | 1.623 |
| video2 | 635 | 273 | 908 |
| video3 | 1.927 | 825 | 2.752 |
| video4 | 1.633 | 701 | 2.334 |
| video5 | 1.158 | 496 | 1.654 |
| video8 | 270 | 117 | 387 |
| video9 | 532 | 228 | 760 |
| video10 | 562 | 240 | 802 |
| **Total** | **7.854** | **3.366** | **11.220** |

Los videos 6 y 7 existen entre los originales, pero no aparecen en el dataset
procesado.

## Videos originales

Antes de la reserva, la carpeta `videos` contenía 20 MP4, equivalentes a 10 pares:

```text
videoN_RGB.MP4   # Espectro visible
videoN_T.mp4     # Térmico/infrarrojo
```

Los videos originales ocupan aproximadamente 23 GB.

## Clases y anotaciones

`labels_all` utiliza tres clases:

| ID | Clase | Descripción |
|---:|---|---|
| 0 | `smoke` | Humo |
| 1 | `fire` | Fuego o llama visible |
| 2 | `person` | Persona |

### Cantidad original de objetos anotados (incluye video9)

| Clase | Train | Test | Total |
|---|---:|---:|---:|
| smoke | 9.488 | 4.086 | 13.574 |
| fire | 7.914 | 3.401 | 11.315 |
| person | 4.148 | 1.740 | 5.888 |
| **Total** | **21.550** | **9.227** | **30.777** |

Las etiquetas están en formato YOLO:

```text
class_id center_x center_y width height
```

Las cuatro coordenadas están normalizadas al intervalo `[0, 1]`.

## Variante sin humo

`labels_no_smoke` elimina las anotaciones `smoke` y reasigna los identificadores:

| Clase original | Resultado |
|---|---|
| `0 smoke` | Eliminada |
| `1 fire` | `0 fire` |
| `2 person` | `1 person` |

Por tanto, para esta variante las clases válidas son:

```text
0 fire
1 person
```

Los archivos `classes.txt` incluidos actualmente en `labels_no_smoke` todavía
enumeran `smoke`, `fire` y `person`; no concuerdan con las etiquetas. Antes de
entrenar con esta variante deben corregirse a solo `fire` y `person`.

Después de retirar el humo quedan 1.712 archivos de etiquetas vacíos en train y
754 en test. Estas imágenes son fondos válidos si el entrenamiento admite
muestras negativas.

## División heredada y división actual

Las carpetas originales `train` y `test` mezclan fotogramas de los mismos
videos. La preparación actual reúne esos fotogramas y los distribuye por
secuencia completa según `configs/split_by_video.json`.
