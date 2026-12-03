# Piloto de reanotación asistida

Se procesaron las **mismas 360 muestras auxiliares**. Hay 120 por dominio. Las 48 muestras RGBT-3M quedaron en el piloto de referencia anterior. Ni los videos 1 y 9 de RGBT-3M ni FireMan-UAV-RGBT aportaron datos a la inferencia, el seguimiento o las decisiones de este piloto. El protocolo de anotación sigue siendo el de la [fase de homogeneización](../dataset_harmonization/annotation_protocol.md).

Los 360 borradores están pendientes de verificación exhaustiva. La cola propone empezar por 279 imágenes por los riesgos observados y concentrar la medición inicial en **36 casos de referencia ciega**. Las 81 restantes también se mantienen pendientes. [Cola y subconjunto de evaluación](review_queue.csv) · [Estado humano de las anotaciones](review_status.json)

## Herramientas y costo medido

La inferencia utilizó dos ONNX publicados y YOLO11n COCO local. Los modelos se ejecutaron por separado. La memoria RSS abarca todo el proceso de Python. El pico de GPU mide el asignador de PyTorch para la corrida de personas. La columna CPU indica la ejecución de ONNX sin usar la GTX.

| Herramienta | Clases o función | Backend | Tiempo para 360 imágenes | RSS pico | VRAM asignada pico |
|---|---|---|---:|---:|---:|
| R3-E6 YOLOv8s a 768 | Fuego y humo | OpenCV DNN CPU | 68,89 s | 1.074 MiB | — |
| V6A YOLO11n a 1.280 | Humo | OpenCV DNN CPU | 96,81 s | 978 MiB | — |
| YOLO11n COCO a 640 | Persona | GTX 1650, lote 4 | 4,04 s | 1.522 MiB | 137 MiB |
| Integración de cajas y morfología | Propuestas, geometría y registro | CPU | 3,64 s | 753 MiB | — |
| Propagación por flujo óptico | Intervalos FLAME2-DT e IGNITE | CPU | 5,53 s | 748 MiB | — |

La reserva máxima de PyTorch para personas fue 180 MiB. Las cifras no incluyen la descarga ni la revisión humana. Los dos ONNX usan confianza mínima 0,20 y NMS por clase con IoU 0,55. YOLO de personas usa 0,12 y NMS 0,55. Las bandas de confianza son heurísticas de priorización. Las puntuaciones de los modelos no están calibradas entre sí. [Mediciones y huellas de los pesos](summary.json)

R3-E6 declara FASDD_CV como el origen principal del modelo final y D-Fire en su fase histórica. V6A declara D-Fire train y pyro-sdis. Por ello, el resultado sobre D-Fire es descriptivo y puede incluir ejemplos vistos. Se conserva el identificador del modelo y la huella de cada artefacto. [R3-E6 y procedencia](https://github.com/Supakorn289/fire-smoke-detection-r3e6) · [V6A y procedencia](https://huggingface.co/TianchenGuan/FireSmockDetect-models)

Se evaluaron Grounding DINO y SAM 2 como opciones de diseño. Grounding DINO podría aportar un candidato independiente para humo tenue o personas cenitales. SAM 2 ofrece máscaras y propagación en video y podría probarse en clips donde el flujo óptico pierde una identidad. En este piloto se priorizaron detectores compactos y seguimiento CPU. Para ambos modelos grandes queda pendiente una medición local de calidad, memoria y tiempo en la GTX 1650. [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-tiny) · [SAM 2](https://github.com/facebookresearch/sam2) · [Flujo óptico de OpenCV](https://docs.opencv.org/4.x/d4/dee/tutorial_optical_flow.html)

## Comparación de propuestas

Estos son resultados de coincidencia geométrica. Se empareja por clase uno a uno a IoU ≥0,50. La referencia original tiene omisiones y criterios diferentes. IGNITE carece de etiquetas originales de fuego, humo y persona que permitan esa comparación.

| Fuente | Fuego R3-E6 | Humo R3-E6 | Humo V6A | Humo coincidente entre ambos | Persona COCO |
|---|---:|---:|---:|---:|---:|
| FLAME2-DT | 35 | 266 | 140 | 102 | 4 |
| IGNITE | 9 | 100 | 72 | 47 | 6 |
| D-Fire | 175 | 108 | 94 | 49 | 22 |

- **FLAME2-DT.** R3-E6 coincidió con 15 de 181 cajas originales RGB de fuego y con 113 de 439 de humo. V6A coincidió con 74 de 439 originales de humo. Ambos detectores coinciden en algunas plumas y discrepan sobre muchas instancias o sus límites. Las cajas IR se conservan como regiones calientes y el visor puede mostrarlas de forma separada. Hubo señal de desplazamiento superior a 8 px en 5 de los 7 pares con una estimación utilizable de registro.
- **IGNITE.** La morfología redujo de 1.275 a 1.031 las regiones de máscara al comparar componentes directas de al menos 16 píxeles con cierre 5 × 5. En este piloto ninguna obtuvo el apoyo RGB requerido de fuego a la regla fijada. Las 1.031 quedan como regiones calientes ambiguas. Esa ausencia de corroboración deja abiertas las hipótesis de llama oculta, brasa o superficie caliente. Las 28 máscaras vacías mantienen estado desconocido. El estimador de registro obtuvo evidencia solo en 3 de 120 imágenes.
- **D-Fire.** R3-E6 coincidió con 90 de 125 cajas de fuego. En humo, V6A coincidió con 56 de 81 y R3-E6 con 45. COCO propuso 22 personas en nueve imágenes. Un modelo de personas puede confundir un anuncio o equipo con una persona aunque su puntuación sea alta. [Inspección visual de personas del piloto anterior](../dataset_harmonization/person_candidate_review.csv)

El borrador combinado reúne **1.090 cajas listas para inspección**, 826 originales RGB utilizables y 264 sugerencias sin pareja geométrica. Se evita añadir una segunda caja sobre la misma instancia cuando coincide por clase e IoU. Los candidatos de fuego y humo pueden inspeccionarse por modelo. Se detectaron dos degeneradas en FLAME2-DT y dos desbordamientos materiales en D-Fire. Se recortaron 80 candidatos a los límites, 78 con exceso pequeño en FLAME2-DT. Se excluyen duplicados exactos si aparecen. El TXT original se conserva. Entre las sugerencias sujetas a revisión se generaron 77 propuestas de cambio del borde de humo y dos agrupaciones de fuego en D-Fire. En esos dos casos una componente visible continua y una caja del detector respaldan revisar un posible frente compartido. El criterio de separación exige dos detecciones y componentes visibles distintas. En el piloto no produjo sugerencias. [Resumen y diferencias por clase](summary.json) · [Ejemplo de agrupación WEB10906](examples/WEB10906_fire_edit.jpg) · [Ejemplo de agrupación WEB10954](examples/WEB10954_fire_edit.jpg)

## Qué aportó el seguimiento

Se ordenaron los fotogramas por secuencia e índice. El primer fotograma seleccionado y el siguiente a un hueco, cambio de escena o seguimiento inestable se tratan como fotogramas clave. Dentro de cada intervalo elegible, el flujo óptico compara todos los fotogramas intermedios. La caja avanza con el movimiento local de puntos que coinciden de ida y vuelta. El intervalo se corta por falta de fotogramas, cambios grandes de escena o geometría, deriva, apariencia cambiante o identidades competidoras. Se comprueba el retorno a la caja inicial y la corroboración de una detección del mismo tipo en el otro extremo. Las diferencias salen como posibles apariciones, desapariciones o pérdidas de seguimiento.

| Fuente | Intervalos en la muestra | Largo o incompleto | Interrumpido por imagen o escena | Sin pista corroborada | Con trayectoria revisable |
|---|---:|---:|---:|---:|---:|
| FLAME2-DT | 115 | 41 | 34 | 29 | 11 |
| IGNITE | 116 | 81 | 31 | 4 | 0 |

Las 11 trayectorias de FLAME2-DT corresponden a humo y conectan 19 fotogramas elegidos. Entre las trayectorias aceptadas por los filtros, la IoU mediana respecto a la detección final fue 0,826 y la de retorno 0,954. Esas cifras miden estabilidad técnica entre candidatos. Se necesita confirmación visual para comprobar que una misma pluma sigue representada. El piloto se diseñó con separaciones para cubrir escenas distintas, lo cual limita la cantidad de intervalos aprovechables. En IGNITE, las escenas presentaron mayor separación entre las muestras y muchas situaciones en las que el movimiento no se pudo comprobar. [Diagnóstico de cada intervalo](temporal_intervals.csv)

## Revisión priorizada y estimación del esfuerzo

Desde la raíz del repositorio, inicia el visor:

```bash
python -m scripts.serve_harmonization --port 8766 --directory artifacts/harmonization_auto_v2
```

Abre [el visor local](http://127.0.0.1:8766/review.html). **Primera pasada** filtra las situaciones de más riesgo. Puedes filtrar por confianza, contradicción entre modelos, inconsistencia temporal, ambigüedad semántica o problemas de alineamiento. **Añadir borrador combinado** carga la base de trabajo. Puedes elegir las capas de cada detector, comparar originales o dibujar cajas nuevas. También puedes dibujar sobre la térmica usando la rejilla compartida.

Si el visor ya responde en el puerto 8766, abre la página directamente. El navegador guarda los borradores por dirección y puerto, así que conviene mantener la misma URL al retomar una revisión.

El visor actual se sirve sobre el piloto existente y conserva su dirección y la clave de los borradores del navegador. La vista triple compara RGB original, térmica original y el canal monocromático de 8 bits que lee el cargador. Puedes ajustar los niveles negro y blanco en el canal de 8 bits y restablecerlos cuando quieras. La rueda acerca alrededor del cursor. Elige **Desplazar** o arrastra con Alt para mover todas las vistas juntas. **Ampliar** ocupa el área de comparación con un panel y **Volver a comparar** recupera los demás. Dibuja en RGB o en cualquier panel térmico desde **Edición**, incluso con zoom. Para IGNITE, **Temperatura bajo el cursor** lee el TIFF radiométrico de 16 bits y muestra °C según la calibración del dataset, en la cuadrícula térmica alineada. En D-Fire solo aparece RGB.

Para medir calidad real, activa **Revisión ciega** antes de ver las propuestas. Verás 12 muestras diversas por fuente. Elige un segundo revisor si es posible. La evaluación contabiliza objetos omitidos, cajas extra, precisión y recall por clase e IoU a partir de esta referencia. En la vista normal, **Comprobar trayectoria** muestra el tramo completo. La aprobación humana añade su caja a los borradores de ambos extremos y registra quién revisó la trayectoria. Las imágenes siguen pendientes hasta comprobar las tres clases y el registro.

```bash
python -m scripts.review_harmonized --pilot artifacts/harmonization_auto_v2/pilot.json \
  --review /ruta/reviews.json --reference /ruta/referencia.json \
  quality --output reports/dataset_harmonization_automation/quality_reviewed.json
```

Omite la segunda ruta si la revisión ciega está en el mismo JSON. El informe calcula tiempos comparados para los fotogramas con medición en ambas pasadas, con las pausas incluidas. Hoy no hay mediciones humanas de duración ni precisión. Como estimación del flujo de trabajo, hay **279 casos para revisión inicial y 81 para la segunda pasada o su auditoría**. Las 11 trayectorias son oportunidades para compartir una revisión de la misma pluma entre dos extremos. Si todas se aceptaran, evitarían volver a dibujar hasta 11 cajas en esas parejas del piloto. Las 1.090 cajas de borrador ofrecen otra vía de ahorro al poder corregirse sobre la imagen. Todavía no dan una tasa fiable de ahorro para las secuencias completas. Evaluar en especial humo fino, incendios pequeños, personas cenitales y cajas aceptadas con alta confianza antes de ampliar. Los conjuntos de propuestas, revisiones y etiquetas verificadas se mantienen en archivos distintos.

## Reproducir

La primera etapa consume el piloto de la fase anterior, YOLO11n COCO y los dos ONNX locales de las publicaciones. La segunda reutiliza la caché de inferencia y añade las capas de geometría, morfología y flujo temporal en carpetas nuevas.

```bash
python -m scripts.harmonization_inference --device 0 --output artifacts/harmonization_auto_inference_repeat.json
python -m scripts.automate_harmonization \
  --detections artifacts/harmonization_auto_inference_repeat.json \
  --output artifacts/harmonization_auto_repeat --report reports/dataset_harmonization_automation_repeat
```

Con CUDA ausente se puede usar `--device cpu`. Los nombres exactos y SHA-256 de los ONNX están en [el código de inferencia](../../scripts/harmonization_inference.py) y [el resumen](summary.json). Las imágenes de ejemplo y los recortes temporales se generan localmente. El constructor de la fase anterior puede usar el manifiesto de este piloto tras la validación. El control de aprobación conserva separadas las propuestas geométricas, las trayectorias revisadas y la supervisión exhaustiva por imagen. La ampliación a los demás fotogramas y el entrenamiento quedan para la evaluación posterior.

## Microfocos y supervisión por clase

En IGNITE abre **Microfocos de IGNITE**. El visor resalta los componentes conexos de la máscara original a 80 °C. En otros umbrales usa el TIFF radiométrico. El área mínima es ajustable y el valor inicial es 1 píxel. Cada propuesta muestra su área y la temperatura máxima. **Comparar anterior, actual y posterior** muestra los vecinos del piloto y su distancia en fotogramas. Estas muestras pueden estar separadas varios fotogramas. Un fotograma sin vecino disponible se indica en el panel.

Selecciona la evidencia de combustión antes de aceptar. **Modificar** redibuja la caja en RGB o térmica. Para agrupar, marca varios componentes y escribe qué permite reconocer un mismo frente. **Rechazar** descarta la propuesta. **Indeterminada** registra la región como ambigua para fuego. Los IDs y resultados de propuestas quedan en el JSON de revisión. El panel de propuestas está desactivado durante la revisión ciega.

En **Supervisión por clase** puedes registrar positivos confirmados, ausencia confirmada, revisión exhaustiva o estado desconocido para humo, fuego y persona. **Guardar revisión parcial** conserva las cajas confiables y la incertidumbre. Las cajas o propuestas de fuego indeterminadas se exportan como regiones ambiguas para la pérdida parcial. Las categorías de evidencia viajan como metadatos de revisión y conservan las tres clases de salida.

La construcción normal utiliza revisiones verificadas. Para producir una salida separada, añade `--include-partial` a `build` con `--cohort all` y elige carpetas nuevas con `--rgbt` y `--dfire`. Se escriben `dataset_partial.yaml` y `partial_supervision.json`. La ruta RGB–T se conecta al experimento existente `experiments.multidomain partial --data …/dataset_partial.yaml --partial …/partial_supervision.json`. La salida D-Fire conserva su modalidad RGB y la supervisión como metadatos, separada del experimento RGB–T.

### Selección y aceptación de cajas

Activa la capa que quieras revisar. Haz clic sobre varias cajas o márcalas en **Seleccionar desde la lista de cajas** si se superponen. Puedes aceptar o rechazar la selección, redibujar una caja en RGB o térmica o usar las herramientas **Aceptar con clic** y **Rechazar con clic**. **Aceptar todas las cajas IR** copia las anotaciones IR originales elegibles desde cualquier capa. **Aceptar todas las cajas de la capa actual** copia las propuestas u originales visibles de humo, fuego y persona. Las regiones calientes sin clase se revisan en el flujo de microfocos o mediante la adopción explícita por ID.

Las cajas copiadas aparecen en **Edición** como pendientes de revisar. Puedes seguir trabajando en la capa de origen tras aceptar. El visor evita volver a copiar una misma fuente o cajas de la misma clase con IoU de al menos 0,95. **Deshacer** o Ctrl+Z revierte la última edición de cajas del fotograma en la sesión actual.

### Modo básico

El visor abre en **Básico** con el RGB y la térmica lado a lado. Pulsa sobre una caja para seleccionarla, arrastra su interior para moverla y arrastra una esquina seleccionada para ajustar el tamaño. Arrastra en un espacio libre para dibujar. Usa Mayús+arrastrar si necesitas dibujar sobre una caja existente. El menú **Atajos** muestra las teclas de navegación, clases, edición y zoom.

**Guardar y siguiente** conserva las cajas como borrador. Para declarar ausencia por clase o exportar etiquetas verificadas, usa **Avanzado** y completa la revisión y el registro. Del selector RGBT-3M se cargan las 48 muestras de desarrollo del piloto de referencia. El JSON exportado corresponde al piloto activo. El RGBT-3M de referencia y el piloto auxiliar conservan sus huellas y borradores anteriores por separado.

Si mueves la raíz de los datasets a otro volumen, arranca el servidor con `--media-root /ruta/RGB_IR_RGBT3M_Dataset`. Se resuelven las rutas para el visor sin cambiar los manifiestos. Si el volumen vuelve a estar disponible durante la sesión, pulsa **Reintentar carga**.
