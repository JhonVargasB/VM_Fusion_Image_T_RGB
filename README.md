# Dataset RGB–Térmico RGBT-3M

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
procesados restantes aún mezcla secuencias; queda pendiente redefinirla por video.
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

## Precaución sobre la división train/test

Originalmente, train y test contenían fotogramas de los mismos ocho videos;
tras reservar video9 siguen compartiendo los otros siete videos procesados. Esto
puede causar fuga temporal: fotogramas casi consecutivos de una secuencia pueden
estar en ambos conjuntos y producir métricas demasiado optimistas.

Para medir generalización entre escenas se recomienda crear una división por
videos completos, dejando algunos videos exclusivamente para test. Antes de
hacerlo conviene comprobar que las tres clases queden suficientemente
representadas en ambas particiones.

