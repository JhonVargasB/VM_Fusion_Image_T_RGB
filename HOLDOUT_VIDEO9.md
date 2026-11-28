# Prueba final independiente — video9

Reservado el 13 de noviembre de 2026. Este conjunto se excluye del entrenamiento,
la validación y el test de desarrollo, la selección de hiperparámetros y el ajuste de
trackers o alertas. La evaluación final no debe usarse para reajustar modelos.

## Contenido

```text
holdout_video9/
├── videos/             # video9_RGB.MP4 y video9_T.mp4 originales
├── rgb/                # 760 imágenes RGB
├── ir/                 # 760 imágenes térmicas alineadas con RGB
├── labels_all/         # 760 etiquetas: 0 smoke, 1 fire, 2 person
├── labels_no_smoke/    # 760 etiquetas: 0 fire, 1 person
├── manifest.csv        # Rutas originales y nuevas, tamaños e inodes originales
├── verification.json  # Resultados de las comprobaciones de integridad
└── README.md
```

Se unificaron 532 pares de la antigua partición train y 228 de test. Los nombres
originales se conservan. El manifiesto permite identificar el split de origen y
reconstruirlo. Los archivos se movieron dentro del mismo disco, sin recodificar.
Las etiquetas originales no se modificaron.

La verificación contabilizó 10 anotaciones smoke, 760 fire y 1.520 person.
La clase humo tiene poca representación en este holdout; sus métricas deben
interpretarse con esa limitación.

Cada imagen RGB tiene un archivo IR y una etiqueta en cada variante con el mismo
nombre base. Las imágenes procesadas tienen resolución 640 × 480. Los MP4 son
los originales: no se presupone que estén espacialmente registrados como los JPG.

Se copiaron los archivos classes.txt originales. ADVERTENCIA: el classes.txt de
labels_no_smoke sigue enumerando tres clases y es inconsistente con los IDs de
sus anotaciones. El mapeo correcto de esa variante es 0 fire, 1 person.

Este holdout corresponde a una sola secuencia; sus resultados no bastan para
demostrar generalización a todos los escenarios. Las imágenes no proporcionan
IDs de seguimiento. El protocolo actual divide los videos restantes por secuencia
completa en entrenamiento, validación y test. Video9 permanece fuera de los tres
conjuntos y su par de MP4 queda reservado para la prueba final con la
configuración fijada. Consultar `configs/split_by_video.json` y el README del
proyecto para el reparto actual.
