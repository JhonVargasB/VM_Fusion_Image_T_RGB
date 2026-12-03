# Homogeneización de RGBT-3M, FLAME2-DT, IGNITE y D-Fire

Se prepararon 120 imágenes o pares por fuente auxiliar y 48 pares de referencia, ocho de cada video de entrenamiento de RGBT-3M. El piloto conserva enlaces al material original, propuestas geométricas y propuestas de persona. La revisión de candidatos de persona es exploratoria. La referencia ciega de 36 fotogramas y la verificación exhaustiva por imagen están listas para revisión. Todavía hay **0 imágenes aprobadas para exportar**. Se mantuvieron los videos 1 y 9 fuera de las anotaciones, las propuestas y la selección del criterio.

## Diagnóstico

El error del modelo y el de las anotaciones deben medirse por separado. M0 y M2 históricos alcanzaron 20,65 % y 33,12 % de mAP50 máximo en validación. En las corridas comparables de fusión media, M5 base obtuvo 27,12 %, M6 con CPCA 41,04 % con sus mejores pesos y M7 26,80 %. M6 bajó a 16,64 % de mAP50 de fuego y persona en la evaluación exploratoria archivada del video 9. Los perfiles A0/A1/A3–63 obtuvieron 48,34/60,72/53,31 % de AP50 de fuego en el video 1, y 33,39/21,42/15,13 % en el video 9. No se atribuye la caída a una sola causa. Las métricas reflejan cambios de escala, escenas, modalidad y criterio. La tabla de M0–M7 solo contiene resultados que existen en el repositorio. Las arquitecturas M1, M3 y M4 permanecen disponibles sin atribuirles resultados de estas corridas. [Curvas históricas](../thermal_protocol/curves_summary.csv) · [Comparación experimental](../thermal_protocol/README.md) · [Video 9 archivado](../thermal_protocol/video9_comparison.csv)

P1 obtuvo 94,91 % de recall de humo en entrenamiento y 2,01 % en validación. En el archivo exploratorio, D-Fire aumentó el recall de fuego frente a P0 base y también multiplicó sus falsos positivos a confianza 0,25. Las corridas difirieron en inicialización y presupuesto planificado. Esto apoya investigar diversidad, escala y criterios de caja con controles que cambien un solo factor. [Diagnóstico previo y límites de la comparación](../thermal_protocol/README.md)

### Referencia de entrenamiento

El censo usa exclusivamente los 8.837 pares y los TXT originales de entrenamiento. Medianas respecto al área de cada imagen. Las 48 comparaciones visuales muestran distintas escalas y estados de escena. Las omisiones observadas se documentan en el protocolo y conservan las etiquetas originales.

| Video | Pares | Fotogramas con más de un fuego | Fotogramas con humo | Área mediana de humo | Fotogramas con persona |
|---|---:|---:|---:|---:|---:|
| 2 | 908 | 0 | 908 | 8,44 % | 548 |
| 3 | 2.752 | 308 | 2.752 | 0,95 % | 1.051 |
| 4 | 2.334 | 563 | 2.245 | 11,95 % | 1 |
| 5 | 1.654 | 1.048 | 1.654 | 12,26 % | 1 |
| 8 | 387 | 0 | 139 | 0,38 % | 313 |
| 10 | 802 | 0 | 8 | 0,22 % | 547 |

El video 3 aporta tanto humo lejano como penachos cercanos y varias cajas por imagen. En los videos 4 y 5 se ven focos separados dentro de humo de mayor extensión. En 8 y 10 se ven focos individuales cerca de personas, con señal térmica más compacta. Los videos 2 y 3 tienen fondos térmicos muy distintos y niveles de gris poco uniformes. El protocolo usa contexto visual y térmico, continuidad y evidencia de combustión. Un caso de persona omitida se documenta con dos fotogramas del video 5. El censo encontró una caja duplicada de persona en el video 2 y cero cajas de área nula entre los videos de referencia. [Protocolo ilustrado](annotation_protocol.md) · [Censo y distribuciones](pilot_summary.json)

## Herramientas y criterio del piloto

- **YOLO11n COCO local** sobre RGB genera propuestas de persona. Procesó 360 imágenes en 15,1 s en CPU, por lotes de ocho. Se conservó la puntuación desde 0,12 y se marcó alta confianza a partir de 0,55. La revisión visual determinó que un anuncio con una persona impresa también superó 0,55. El umbral solo ordena propuestas. [Modelo y modo de predicción](https://docs.ultralytics.com/models/yolo11/)
- **FLAME2-DT** conserva por separado originales RGB, IR y fusión. Se verificó que los 1.280 TXT fusionados son la unión exacta de las filas RGB e IR. Las cajas IR entran al visor como candidatos térmicos ambiguos. Un 90 % de cobertura de la caja menor sugiere mirar una relación, y el revisor decide si ambos candidatos describen la misma instancia. El cargador usa el PNG monocromático recuperado. La térmica original de pseudocolor se conserva para inspección. [Auditoría de FLAME2-DT](../flame2_dt/diagnostico.txt)
- **IGNITE** conserva los TIFF radiométricos, máscaras ≥80 °C y las propuestas existentes de cierre 5 × 5 con soporte original de al menos 16 píxeles. Usa los PNG de ventana fija 10–190 °C. Se generaron PNG solo para los 39 pares seleccionados cuyo derivado previo carecía de caja candidata. Las propuestas se mantienen en la categoría auxiliar de región caliente. [Auditoría y calibración](../ignite_preparacion/diagnostico.txt)
- **D-Fire** aporta propuestas iniciales de fuego y humo sobre RGB. La interfaz conserva los TXT vacíos como casos desconocidos hasta revisar las tres clases. El origen WEB, AoF o PublicDataset orienta el muestreo. Los prefijos no identifican eventos independientes. D-Fire tiene su propia salida de tres canales.
- **Revisión temporal** permite cotejar el anterior y el siguiente par seleccionados de la misma secuencia. La propagación automática queda como una opción para después de validar el piloto. Grounding DINO podría servir para evaluar propuestas adicionales de humo y SAM 2 para seguir contornos a partir de una caja revisada. Su costo de inferencia y el riesgo de propagar errores se evaluarían en un subconjunto antes de adoptarlos. Los modelos propios fallaron en humo fuera del entrenamiento, así que el piloto prioriza cajas originales y corrección humana para esa clase. [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) · [SAM 2](https://github.com/facebookresearch/sam2)

## Qué se obtuvo

Selección con semilla 42, estratos por secuencia y tamaño de caja original o fracción de máscara. Se buscaron escenas sin cajas visibles, penachos, focos de varios tamaños y casos con potencial de desalineación. Entre los pares seleccionados con número de fotograma hay al menos cuatro números de separación dentro de cada secuencia y se descartaron vecinos visuales con distancia Hamming de pHash ≤4. La selección es deliberadamente diversa y sus frecuencias no estiman prevalencia en el corpus. FLAME2-DT conserva predominio de penachos grandes y solo una imagen de la muestra sin etiquetas RGB de fuego o humo. La referencia ciega alterna secuencias o estratos, con 12 casos por fuente auxiliar. [Selección y hashes perceptuales](pilot_selection.csv)

| Fuente | Disponibles | Piloto | Originales relevantes en el piloto | Propuestas adicionales o ambiguas |
|---|---:|---:|---|---|
| FLAME2-DT | 1.280 | 120 | 2.812 filas fusionadas. De ellas, 621 proceden de RGB y 2.191 de IR | 2.190 regiones IR válidas aún ambiguas. 66 pares con relaciones geométricas RGB–IR. Cuatro propuestas de persona en tres pares |
| IGNITE | 1.854 | 120 | 28 máscaras vacías y 11 con señal por debajo del mínimo del método | 1.031 regiones calientes ambiguas. Seis propuestas de persona en cinco pares |
| D-Fire | 21.527 | 120 | 206 cajas RGB, con 13 imágenes sin cajas originales | 22 propuestas de persona en nueve imágenes. Ocho de alta confianza |

En FLAME2-DT aparecieron dos cajas degeneradas. El área mediana de fuego fue **0,081 % en RGB** frente a **0,798 % en IR**. El área mediana del humo anotado fue **7,80 %**. En D-Fire el humo mediano del piloto ocupó **0,61 %**, frente a **14,24 %** en la auditoría del corpus. La diferencia refleja el muestreo enfocado que incluyó humo de menor extensión. IGNITE produjo regiones calientes de área mediana **0,034 %**. El control de registro existente solo dio una estimación utilizable en 4 de los 120 pares IGNITE seleccionados. Los demás requieren cotejo visual al validar sus cajas. [Distribuciones por clase, ancho, alto, área, cajas por imagen, duplicados y bordes](pilot_summary.json)

Se inspeccionaron visualmente las 32 propuestas de persona. El asistente encontró evidencia visible en 13, rechazó 9 y dejó 10 ambiguas. De las 8 propuestas de alta confianza, 7 mostraban personas y 1 era una figura impresa. Se observó una persona omitida en FLAME2-DT 7_frame_0009. También se encontraron vehículos en IGNITE, madera y un anuncio en D-Fire entre las propuestas. Esta inspección mide la utilidad de los candidatos vistos. El recall, la precisión geométrica y los objetos omitidos requieren una anotación exhaustiva de referencia. [Revisión visual por candidato](person_candidate_review.csv) · [Ejemplo de omisión en FLAME2-DT](examples/flame2_dt_03.jpg) · [Escenas IGNITE](examples/ignite_02.jpg) · [Casos D-Fire](examples/dfire_04.jpg)

Las láminas muestran RGB, térmica original cuando existe, etiquetas originales y propuestas. El visor permite incorporar, eliminar o redibujar cajas y registrar los IDs de varios focos cuando se agrupan. Todavía no se contabilizan cambios de anotación como resultados verificados. [Estado de revisión y métricas pendientes](review_status.json)

## Reproducir el piloto

Trabaja desde la raíz del proyecto con el entorno ia activo. Usa una salida nueva para mantener el piloto anterior.

```bash
python -m scripts.harmonize_datasets --device cpu --per-aux 120 --seed 42 \
  --output artifacts/harmonization_pilot_v2 --report reports/dataset_harmonization/pilot_v2
```

Las rutas de fuentes y pesos se pueden ajustar con las opciones del comando. El piloto local v1 puede revisarse directamente.

## Validar y corregir en el visor

Desde la raíz del proyecto, inicia el visor local y abre [Revisión RGB–T](http://127.0.0.1:8765/review.html).

```bash
python -m scripts.serve_harmonization --port 8765 --directory artifacts/harmonization_pilot_v1
```

1. Elige un dataset. Para obtener la referencia, activa **Revisión ciega** antes de mirar las originales o propuestas. En esa vista solo aparecen los 12 casos seleccionados por fuente.
2. Compara RGB original, térmica original y el canal de entrenamiento de 8 bits, con zoom, desplazamiento y cajas sincronizadas. Para dibujar, arrastra en un panel RGB o térmico en la capa Edición. En modo normal puedes copiar cajas RGB, añadir las sugerencias de persona o adoptar una propuesta por ID. Para agrupar, dibuja la caja definitiva, vincula las fuentes y quita las cajas que sustituye. [Controles del visor](../dataset_harmonization_automation/README.md#revisión-priorizada-y-estimación-del-esfuerzo)
3. Ajusta la evidencia de cada caja y marca el estado de registro. Usa **Marcar verificada** tras revisar las tres clases en toda la imagen. Los casos con evidencia insuficiente pueden quedar ambiguos o excluidos.
4. Exporta el JSON. Los borradores se guardan localmente en el navegador. Guarda un JSON independiente si otra persona hace la revisión ciega para evitar que ambos vean las decisiones de la otra. Mide concordancia de clase y geometría a IoU 0,50, detecciones extra, omisiones y la mediana de tiempo de revisión.

```bash
python -m scripts.review_harmonized --review /ruta/reviews.json --reference /ruta/referencia.json \
  quality --output reports/dataset_harmonization/quality_reviewed.json
```

Se puede omitir la segunda ruta si el JSON ya incluye la revisión ciega. Las métricas con referencia ausente aparecen como null. El informe compara geometría original y revisada sobre las mismas imágenes y registra si coinciden las identidades de los revisores. Se recomienda adjudicar desacuerdos y comprobar registro, especialmente para objetos pequeños, antes de aprobar el piloto. Para humo tenue, revisar por separado detección de la instancia y coincidencia del borde.

## Construcción posterior

Comando habilitado para cuando se revise la calidad del piloto. Toma únicamente las decisiones exhaustivas marcadas como verificadas. Las carpetas se crean nuevas. El conjunto RGB–T parte del reparto existente de RGBT-3M y añade solo auxiliares verificados a train. La validación conserva las 1.623 etiquetas preparadas del video 1 mediante enlaces. El video 9 y FireMan-UAV-RGBT se mantienen fuera. D-Fire permanece como RGB de tres canales y contiene solo train dentro de esta fase.

```bash
python -m scripts.review_harmonized --review /ruta/reviews.json build --approve-pilot
```

Cada salida contiene dataset.yaml compatible con PairedDataset, pairs.json, imágenes enlazadas, etiquetas derivadas, manifiestos CSV y JSONL, versión y huella del protocolo, hashes de las fuentes, métodos y estado de revisión, auditoría de duplicados, distribución y plan de muestreo. El cuarto canal se enlaza en térmica. Se verifica la forma del tensor de cada dominio de entrenamiento. El constructor compara hashes exactos y usa pHash para detectar candidatos entre dominios y particiones. Aparta auxiliares dudosos y conserva el reparto ya fijado. La coincidencia perceptual es un filtro conservador y necesita adjudicación de casos difíciles. FLAME2-DT y las cuatro secuencias de IGNITE se separan como dos grupos conservadores de fuente. Sus secuencias internas quedan en el mismo conjunto hasta documentar independencia de eventos. No se infieren eventos a partir de los prefijos de D-Fire.

El plan de muestreo asigna masa igual a los dominios y divide cada masa entre grupos y muestras. Es una propuesta que aún no se activa en el entrenamiento. Para el experimento futuro, limitar muestras por bloque temporal y comprobar cobertura de humo fino, fuego pequeño, personas, escenas negativas, noche, contraluz y tipos de vegetación. Las proporciones reales dependen de las revisiones y aparecerán en statistics.json y en el informe de calidad por dominio.

| Experimento | Comparación futura |
|---|---|
| P0 | Referencia RGBT-3M. Ejecutar la variante M5 solo RGBT-3M como control de arquitectura de esta fase |
| P1–P5 | Transferencia secuencial ya existente |
| P6 | M5 con entrenamiento conjunto RGB–T y etiquetas verificadas según el protocolo |
| P7 | Preentrenamiento RGB de D-Fire y adaptación de las capas compatibles de la rama RGB de M5 antes de P6 |
| P8 | P6 seguido de fine-tuning en RGBT-3M. Igualar el presupuesto total de actualizaciones con su control |
| Control de anotaciones | Construir dos salidas con exactamente las mismas imágenes que el revisor marcó como originales compatibles. Usar --cohort original y --cohort matched_reviewed en carpetas distintas. IGNITE no tiene etiquetas de detección originales para este control |

Conservar semilla, pesos iniciales, resolución, asignación por video, augmentación y validación al comparar. Informar AP por clase y recall de fuego pequeño a igual presupuesto de falsos positivos. Reservar un evento externo de incendios para generalización una vez congelados los modelos y umbrales. Los entrenadores P6–P8 y el muestreo balanceado quedan para la fase de entrenamiento. Los scripts actuales generan, verifican y exportan sus insumos.

## Esfuerzo y limitaciones de redistribución

Para 24.661 imágenes y pares auxiliares, revisar exhaustivamente 30, 60 o 120 segundos por muestra supondría unas **206, 411 o 822 horas**, antes de una segunda pasada, adjudicación y correcciones de registro. Para las 360 imágenes del piloto, serían **3, 6 o 12 horas**. Son escenarios de planificación. El visor registra tiempos para calcular una estimación empírica por dominio y tomar una decisión sobre el alcance. La revisión de material temporal repetido se puede reducir tras validar que una propagación asistida conserva las cajas correctas.

- **RGBT-3M.** La página institucional publica el dataset para investigación y pide citar el artículo. El acceso público y la licencia del artículo por sí solos no establecen el alcance de redistribución de las imágenes y anotaciones. [Página del laboratorio](https://complex.ustc.edu.cn/sjwwataset/list.htm) · [Artículo](https://www.mdpi.com/2072-4292/17/15/2593)
- **FLAME2-DT.** El espejo ObjEarth declara CC BY-NC 4.0 para la colección. El repositorio original consultado no muestra una licencia específica para sus archivos. Antes de publicar derivados, confirmar los derechos de las imágenes y anotaciones de origen, y respetar atribución y restricción no comercial del espejo. [Ficha de ObjEarth](https://huggingface.co/datasets/ObjEarth/ObjEarth-Data) · [Publicación original de FLAME2-DT](https://github.com/Philharmy-Wang/FLAME2_DT)
- **IGNITE.** La ficha declara CC BY 4.0. Conservar atribución, vínculo de licencia, versión y nota de modificaciones si se redistribuyen los materiales. [Ficha de IGNITE](https://huggingface.co/datasets/Kyoma001/IGNITE-fire-dataset)
- **D-Fire.** El repositorio declara CC0 para su colección. Los contenidos de terceros conservan los términos de sus proveedores según la documentación vigente, en especial PublicDataset. Verificar archivo por archivo antes de publicar imágenes y conservar créditos. [Licencia del repositorio](https://github.com/gaia-solutions-on-demand/DFireDataset/blob/master/LICENSE) · [Orígenes de terceros](https://github.com/gaia-solutions-on-demand/DFireDataset/blob/master/README.md#globe_with_meridians-public-dataset-images)

Las láminas, enlaces y medios son locales. Las versiones de supervisión, pesos y archivos originales conservan sus propios términos. Los resultados automáticos y la revisión visual de este informe se pueden reproducir a partir de los manifiestos de esta fase.
