# Infraestructura experimental RGB–T

Las pruebas cortas usan simulaciones o fotogramas de desarrollo. Sirven para comprobar el cargador, los gradientes, los checkpoints y la evaluación. La comparación de precisión queda pendiente de las cohortes revisadas y de corridas con el mismo presupuesto.

El repositorio incluye los indicadores en JSON. Los comandos de este informe generan las galerías visuales y los archivos de detalle en el entorno local.

| Componente | Hipótesis | Verificado | Pendiente |
| --- | --- | --- | --- |
| Aumentos RGB–T | Variar apariencia y pequeños errores de registro facilita generalizar sin desplazar las cajas | Pruebas de geometría y aislamiento de canales, [paneles](augmentation/examples.json) sobre seis pares de desarrollo | Medir el efecto por perfil y revisar la semántica del copy-paste |
| Muestreo | Reducir fotogramas redundantes y equilibrar procedencias mejora la cobertura | Presupuesto fijo, semillas y registro de la distribución consumida | Definir eventos compartidos y medir las frecuencias en la cohorte definitiva |
| M2, M5 y P6–P8 | Separar el efecto de la homogeneización, D-Fire y el ajuste final | Sondas de las etapas conjuntas, de transferencia RGB y del ajuste final | Comparaciones completas con las cohortes aprobadas |
| Pérdida parcial | Enmascarar negativos desconocidos conserva las cajas confiables | Gradientes sintéticos y sonda M2 sobre pares reales con un manifiesto artificial | Adjudicar estados por imagen, clase y región antes de evaluar su utilidad |
| Optuna | Evaluar media y peor escenario reduce el incentivo a optimizar para un único video | SQLite reabierto y un ensayo mínimo completado en dos folds | Fijar presupuesto y ejecutar una búsqueda después de aprobar los datos |
| Validación agrupada | Separar videos o incendios completos reduce la correlación entre entrenamiento y validación | Seis folds de 60 pares de entrenamiento y 12 de validación, [agregación por clase y tamaño de dos folds](grouped_sizes_smoke.json) | Confirmar qué videos comparten evento y evaluar la cohorte completa |
| P2 | Un mapa de stride 4 puede recuperar fuego pequeño | Grafo real, transferencia compatible, round-trip del checkpoint y [benchmark](p2_benchmark/benchmark.json) | Medir AP, recall por tamaño y costo de entrenamiento |
| Falsas alarmas | Escenas revisadas permiten medir frecuencia y persistencia sin confundir omisiones de anotación | Métricas sintéticas y [muestreo de videos 6 y 7](negative_scenes/inventory.json) | Confirmar intervalos negativos por clase y sincronizar las modalidades |
| Diagnóstico de errores | Separar tipos de error y perturbar canales revela patrones que oculta el promedio | [Galerías RGB–T](error_smoke/rgbt/), [RGB aplanado](error_smoke/flatten_rgb/), [térmica aplanada](error_smoke/flatten_thermal/) y [activaciones](activation_smoke/) | Repetir con checkpoints entrenados y verdad de referencia revisada |

## Preparación y sondas

Desde la raíz del repo con el entorno `ia` activo. Los comandos que generan archivos necesitan una salida nueva. `--smoke` ejecuta una actualización por etapa, comprueba los gradientes y vuelve a cargar el checkpoint. Para ensayos normales, `--steps` cuenta lotes y pasos del optimizador por época, con acumulación de uno. Mantener iguales semilla, inicialización, resolución, tamaño de lote, perfil, muestreo y presupuesto al comparar. El registro `budget.json` cuenta llamadas al optimizador. Un warmup con LR cero puede dejar el primer paso sin modificar pesos.

```bash
python -m unittest discover -q
python -m experiments.grouped_validation prepare --limit 12 --output artifacts/folds_demo
FOLD=artifacts/folds_demo/fold_01/dataset.yaml
python -m experiments.experimental_probe examples --data "$FOLD" --output reports/aug_demo
python -m experiments.multidomain fold --data "$FOLD" --model m2 --smoke --device cpu --imgsz 128
python -m experiments.multidomain control --data "$FOLD" --model m5-p2 --smoke --device cpu --imgsz 128
python -m experiments.multidomain p6 --joint "$FOLD" --original "$FOLD" --model m5 --smoke --device cpu --imgsz 128
```

El último comando repite un manifiesto para probar el contrato de igualdad de imágenes. No sirve para estimar el efecto del cambio de etiquetas.

Pasaron 40 pruebas unitarias. Las sondas M2 y M5 de P6–P8, pérdida parcial y P2 comprobaron una actualización por etapa y recarga del checkpoint. Cada validación RGB–T de estas sondas consumió cuatro pares de desarrollo. Los dos folds de la agregación por tamaño consumieron doce pares de validación cada uno. Las galerías de errores y activaciones se generaron con un checkpoint técnico.

### Aumentos y muestreo

`--augmentation` admite `control`, `geom`, `rgb`, `thermal`, `mosaic`, `copy`, `dropout`, `registration` y `combined`. `--hyp` admite JSON con `augmentation_strength` y `augmentation_probability` además de hiperparámetros. El aumento geométrico transforma cuatro planos y cajas juntos. Revierte la transformación cuando una caja pierde demasiada área visible. Mosaic ajusta cuatro vistas a un lienzo común. Copy-paste mueve un recorte pequeño que contiene una sola caja y evita solaparlo con otras anotaciones. El recorte incluye contexto, por lo que requiere inspección de bordes y coherencia entre escenas. El desregistro desplaza solo la térmica hasta 2 px antes del redimensionado, limitado también por el tamaño de la caja menor.

El dropout conserva únicamente un sensor cuya evidencia de **todas** las cajas se haya comprobado. Esa indicación se registra como `augmentation_evidence: ["rgb"]`, `["thermal"]` o ambas en el manifiesto. Sin evidencia o en una muestra compuesta se omite. Los ejemplos reales actuales muestran esta protección y la prueba sintética ejercita la eliminación de ambos sensores por separado.

`--sampling uniform` asigna el mismo peso a cada imagen. Combina `domain+event+class+size+temporal` o usa sus factores por separado. El factor temporal usa intervalos de doce fotogramas cuando hay índice de fotograma. `--sequence-cap 0.40` fija un máximo de 40 % de las selecciones principales por secuencia y rechaza presupuestos inviables. `sampling_epoch_*.json` registra también el origen de donantes de mosaic y copy-paste. El límite se aplica a imágenes principales. Documentar por separado cualquier concentración en donantes. Las cajas pequeñas ocupan menos de 0,1 % del área de la imagen original. Las medianas ocupan desde 0,1 % hasta menos de 1 %.

### Cohortes P6–P8 y supervisión parcial

| Comando | Fases |
| --- | --- |
| `control` | RGBT-3M |
| `joint-original` | Pares RGB–T con etiquetas originales compatibles |
| `p6` | Los mismos pares con etiquetas homogeneizadas |
| `p7` | D-Fire RGB de tres canales, luego el conjunto RGB–T de P6 |
| `p8` | Conjunto RGB–T de P6, luego ajuste en RGBT-3M |

Pasar a las estrategias conjuntas `--joint` y `--original`, cada uno con un YAML de cuatro canales y su manifiesto de pares. Se comprueban los IDs, el reparto y los archivos RGB y térmicos. Los manifiestos comparten los tres identificadores de RGBT-3M `0 smoke`, `1 fire`, `2 person`. `--dfire` en P7 toma un YAML RGB y transfiere el último checkpoint de esa fase. La sonda D-Fire utiliza un subconjunto técnico. P8 recibe el RGBT-3M del ajuste vía `--data` y conserva la validación de la fase conjunta. `--epochs` fija el total, con `--aux-epochs` reservadas para la etapa D-Fire de P7 o el ajuste final de P8.

```bash
python -m experiments.multidomain p7 --model m5 --joint "$JOINT_YAML" --original "$ORIG_YAML" \
  --dfire "$DFIRE_YAML" --epochs 10 --aux-epochs 3 --steps 32 --plan
python -m experiments.multidomain p8 --model m2 --joint "$JOINT_YAML" --original "$ORIG_YAML" \
  --data "$RGBT_YAML" --epochs 10 --aux-epochs 3 --steps 32 --plan
python -m experiments.multidomain partial --model m2 --data "$FOLD" --partial "$PARTIAL_JSON" \
  --smoke --device cpu --imgsz 128
```

El manifiesto parcial contiene una entrada por ID de entrenamiento con `states` en orden de clase. `exhaustive` permite negativos fuera de regiones ambiguas, `absent` confirma ausencia, `positive_only` usa las cajas confiables de una clase incompleta y `unknown` omite su pérdida negativa. Ejemplo de una entrada para fuego anotado, humo desconocido y ausencia confirmada de personas, con una región ambigua para personas en coordenadas RGB normalizadas.

```json
{"example_id":{"states":["unknown","positive_only","absent"],"ignore":[{"xyxy":[0.1,0.1,0.4,0.4],"classes":[2]}]}}
```

Las cajas anotadas conservan la asignación y los términos positivos. La máscara de la BCE se aplica a los centros de anclas sobre el lienzo de YOLO, después de aplicar el escalado y padding a las regiones. La regresión y DFL siguen el criterio nativo. Esta variante usa el perfil `control`. La supervisión parcial requiere estados revisados para los ensayos y una validación exhaustiva para interpretar AP. La idea de separar negativos verificados de clases sin verificar está relacionada con [LVIS](https://openaccess.thecvf.com/content_CVPR_2019/html/Gupta_LVIS_A_Dataset_for_Large_Vocabulary_Instance_Segmentation_CVPR_2019_paper.html).

### Folds y Optuna

`prepare` separa por defecto los videos 2, 3, 4, 5, 8 y 10. `--event-map` recibe un objeto JSON `{"2":"evento_a","3":"evento_a"}` cuando se haya confirmado que dos videos corresponden al mismo incendio. Los folds excluyen los videos 1 y 9 y FireMan-UAV-RGBT. El video 1 conserva su validación histórica. `summarize` requiere al menos dos corridas completas con validaciones disjuntas y registra media, desviación poblacional, peor escenario y cobertura. Incluye AP y recall por clase e informa recall por tamaño con confianza 0,25 e IoU 0,50. Las clases o tamaños sin objetos quedan sin valor en el escenario correspondiente.

```bash
python -m experiments.grouped_validation summarize "$RUN_FOLD_A/fold" "$RUN_FOLD_B/fold" \
  --output reports/grouped_evaluation.json
# Ejecutar dos veces para comprobar que se reabre el mismo estudio.
python -m experiments.optuna_multidomain --db artifacts/optuna_demo.sqlite --study demo --demo --trials 1
# Sonda de un ensayo técnico, dos folds y dos pasos por fold.
python -m experiments.optuna_multidomain --db artifacts/optuna_micro.sqlite --study micro --trials 1 \
  --folds "$FOLD" artifacts/folds_demo/fold_02/dataset.yaml --device cpu --imgsz 128 --steps 2
```

Optuna 5.0.0 se verificó con el entorno `ia`. El protocolo se guarda con el estudio, junto con los parámetros y semilla de cada ensayo. Se evalúa un fold por subproceso para liberar memoria al salir. El objetivo de la sonda usa la media del AP50–95 de fuego y su peor valor con el mismo peso. Reabrir la base conserva ensayos completos. Un ensayo abandonado se puede reintentar desde el comienzo tras agotar el plazo de heartbeat. El procedimiento no restaura un checkpoint dentro de un ensayo interrumpido. [Documentación de RDBStorage](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.storages.RDBStorage.html).

### P2 en la GTX 1650

| Arquitectura | Strides de detección | Parámetros | GFLOPs | p50 / p95 (ms) | Pico CUDA asignado (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| M5 | 8, 16, 32 | 2.597.321 | 6,75 | 8,70 / 8,77 | 50,5 |
| M5-P2 | 4, 8, 16, 32 | 2.709.484 | 12,35 | 11,83 / 11,89 | 93,0 |
| M5-P2 sin cabeza P5 | 4, 8, 16 | 1.969.705 | 11,76 | 11,18 / 11,23 | 90,5 |

Se comprobaron las entradas de la cabeza con hooks, además del `stride` declarado. La ruta P2 combina P3 ascendido con una característica de stride 4 del backbone. Se transfirieron los pesos compatibles de COCO mediante la inicialización de M5. La ruta P2 y su rama de detección usan inicialización nativa. La tercera variante conserva el contexto profundo del backbone para el camino descendente y retira la salida P5 de la parte de detección. Ambas variantes usan concatenación sin atención adicional. La latencia incluye forward y NMS con tensor sintético preasignado a 640, batch 1, FP32 y 30 repeticiones. El costo de lectura, preparación RGB–T y entrenamiento requiere otra medición. El profiler suma los operadores con estimación FLOP disponible.

```bash
python -m experiments.experimental_probe benchmark --device 0 --repeats 30 --output reports/p2_repeticion
```

### Alarmas y errores

En cinco posiciones por secuencia, el video 6 muestra caminos, vegetación y un vehículo con firma térmica intensa. El video 7 muestra terrazas, viviendas y laderas. En el muestreo no se distinguieron fuego o humo claros. Los archivos RGB van a 29,97 fps y los térmicos a 30 fps. El video 6 tiene 16.612 fotogramas RGB y 16.631 térmicos. El video 7 tiene 2.727 RGB y 2.732 térmicos. El inventario no encontró pares derivados con el prefijo de esas secuencias. Las tomas en las mismas posiciones relativas no demuestran sincronía. Se requiere verificar correspondencias temporales y espaciales y confirmar intervalos negativos por clase.

```bash
python -m experiments.experimental_audit negative-inventory --output reports/inventario_repeticion
python -m experiments.experimental_audit alarms "$NEGATIVE_FRAMES_JSON" --output reports/alarmas.json
python -m experiments.experimental_audit evaluate --data "$FOLD" --weights "$WEIGHTS_PT" \
  --modalities --precision .70 --fp-budget 128 --output reports/errores_fold
python -m experiments.experimental_audit activation --data "$FOLD" --weights "$WEIGHTS_PT" \
  --index 0 --nodes 2 16 --output reports/activaciones_fold
```

El JSON de alarmas contiene una lista de fotogramas con `clip`, `t`, `dt` en segundos, `confirmed_absent` con clases revisadas y `predictions` con `class` y `confidence`. `confirmed_onset` puede indicar el comienzo de un objeto de una clase y `matched_gt: true` identifica la primera detección que lo recupera. Los intervalos sin ausencia confirmada se excluyen del denominador y cortan episodios. Se informan cajas, fotogramas y episodios falsos por 100 fotogramas, episodios por minuto negativo, duración y tiempos hasta primera alarma y primera detección válida. El presupuesto de `evaluate` es el número máximo de cajas falsas por clase en toda la validación exhaustiva. La tasa correspondiente se informa por 100 fotogramas. Este punto operativo y el conteo temporal de episodios se calculan por separado.

El informe clasifica cajas al umbral de confianza elegido e IoU 0,50, con categorías inspiradas en [TIDE](https://arxiv.org/abs/2008.08115). El AP por grupo usa el criterio de YOLO. Aplanar RGB o térmica es una perturbación y sus resultados pueden reflejar entradas fuera de distribución. Los mapas RMS de activación por nodo muestran dónde se concentran respuestas y tienen alcance descriptivo.
