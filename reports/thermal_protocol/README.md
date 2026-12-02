# Diagnóstico y protocolo térmico RGB–T

## Qué muestran las corridas existentes

La revisión incluyó los 12 historiales con épocas registradas. Las curvas generadas localmente muestran las pérdidas de regresión en entrenamiento y validación y los dos mAP de validación. El [resumen](curves_summary.csv) incluye las épocas planificadas y observadas, los mejores valores y la tasa de aprendizaje. La validación de D-Fire de cuatro imágenes mide funcionamiento. Los resultados archivados del video 9 se usan como evidencia exploratoria.

| Corrida | Épocas observadas y planificadas | Mejor mAP50 de validación | Último mAP50 |
|---|---:|---:|---:|
| M2-P0 directo | 10 / 50 | 25,61 % (e3) | 24,97 % |
| M2-P0 con aumento | 17 / 20 | 32,14 % (e6) | 15,54 % |
| M2-P1 D-Fire | 10 / 10 | 29,23 % (e10) | 29,23 % |
| M5 | 10 / 10 | 27,12 % (e10) | 27,12 % |
| M5 con dos clases | 10 / 10 | 35,74 % (e4) | 22,53 % |
| M5 con recortes en entrenamiento | 10 / 10 | 39,62 % (e6) | 38,13 % |
| M6 con CPCA | 30 / 30 | 41,14 % (e14) | 39,03 % |
| M7 con PPAS y CPCA | 10 / 10 | 29,03 % (e4) | 26,80 % |

- **Duración y sobreajuste.** La pérdida de entrenamiento siguió bajando en M0 y M2 históricos, P0 con aumento, M5 de dos clases y M6, mientras el mAP cayó desde su máximo. En P0 con aumento y M5 de dos clases también subió la pérdida de regresión de validación desde el máximo. M5 y P1 llegaron al mayor mAP50 al final, así que diez épocas podrían no haber cubierto toda su mejora. En M7, el mAP50 alcanzó el máximo temprano y el mAP50–95 terminó en su máximo. En M6, 30 épocas permitieron observar una meseta después de e13–14. Esto justifica presupuestos iguales y conservar la curva completa.
- **Tasa de aprendizaje.** Las corridas revisadas arrancaron con SGD a 0,001. M2-P0 directo terminó en 0,0008218 porque estaba planificado a 50 épocas. M5, P1 y M7 terminaron en 0,000109 con planes de 10. M6 terminó en 0,000043 con un plan de 30. El plan cambia la trayectoria aun al comparar la misma época. Los datos disponibles carecen de un barrido de LR controlado. Mantener 0,001 y la misma trayectoria al comparar tratamientos térmicos.
- **Transferencia.** P1 elevó el mAP50 de validación respecto a P0 al llegar a la época 10. En la evaluación exploratoria del video 9, el recall de fuego subió de 37,27 % a 51,97 %, pero el AP50 de fuego bajó de 24,64 % a 18,34 % y los falsos positivos a confianza 0,25 e IoU 0,50 pasaron de 114 a 582. Es un intercambio de detecciones por falsas alarmas compatible con transferencia negativa para ese criterio. La inicialización y la duración planificada difirieron, por lo que el efecto causal queda abierto.
- **Clases y tamaño.** Train tiene 13.315 cajas de humo, 8.931 de fuego y 2.758 de persona. En validación hay 249, 1.623 y 1.609. El 98,87 % del humo de train viene de cuatro videos. P1 tuvo 94,91 % de recall de humo en train y 2,01 % en validación. Esto apunta a concentración por escena y tamaño, además del desbalance entre dominios. M5 contó 16/680 cajas pequeñas acertadas en validación a confianza 0,25 e IoU 0,50. M5 con recortes de entrenamiento acertó 36/680, principalmente mejoró el fuego mediano y luego acertó 0/204 pequeñas en el test exploratorio. La inferencia con recortes también empeoró al igualar falsos positivos. M5 entrenado con dos clases recuperó más fuego pequeño en validación bajo el mismo presupuesto de falsos positivos y perdió AP de persona. El umbral elegido en validación perdió casi todo el fuego del video 9.
- **Modalidades.** Al aplanar la textura térmica, el AP50 de fuego en el video 1 pasó de 48,34 % a 0,01 % para M5 y de 68,84 % a 5,75 % para M6. Al aplanar RGB, persona pasó a 0 % de AP50 en ambos. El modelo depende de la térmica para fuego y de RGB para persona. El humo ya tuvo AP escaso con ambas modalidades. El artículo describe baja visibilidad del humo en infrarrojo. La ablación usa el mismo checkpoint y es una intervención fuera de la distribución de entrenamiento.

Evidencia complementaria. [Comparación de video 9](../video9_all_models/comparison.csv), [ablación de modalidades](../rgbt_modality_audit/comparison.csv), [recortes en inferencia](../m5_tiled_validation/comparison.csv), [dos clases](../m5_fire_person_thresholds/comparison.csv) y [artículo RGBT-3M](https://www.mdpi.com/2072-4292/17/15/2593).

## Qué se puede inferir del canal térmico

Se auditó cada par alineado del conjunto de desarrollo, 10.460 en total. Se inspeccionaron 21 muestras térmicas y 21 visibles en los MP4, tomadas al 15 %, 50 % y 85 % de cada archivo. Las muestras MP4 por posición relativa sirven para inspección visual y la posición relativa por sí sola no aporta correspondencia exacta entre cámaras. El análisis de cajas usa los **pares alineados**, con percentiles 5, 50 y 95 de cada caja y de un anillo local que excluye la caja. Emplea el nivel térmico codificado en gris.

| Video | Cajas de fuego | Mediana en caja menos mediana del anillo | P95 de caja menos mediana del anillo | Cajas con P95 al menos 5 grises sobre el anillo |
|---|---:|---:|---:|---:|
| 1 | 1.623 | +49,0 | +169,0 | 100 % |
| 2 | 759 | −68,0 | +20,2 | 85,1 % |
| 3 | 1.864 | −34,5 | +26,3 | 91,5 % |
| 4 | 2.352 | +40,5 | +111,4 | 96,4 % |
| 5 | 2.767 | +88,0 | +150,0 | 92,2 % |
| 8 | 387 | +135,0 | +191,0 | 100 % |
| 10 | 802 | +82,0 | +167,0 | 100 % |

Los JPEG auditados y las muestras IR de MP4 tienen R=G=B. No se observó pseudocolor cromático. Persisten posibles LUT monocromáticas y remapeos. Los MP4 térmicos de 2/3/4/5/8 son H.264 8 bits a 900 × 720, rango de video y con referencia a recodificación. Los de 1/10 son de 640 × 512 y llevan un identificador de codificador distinto. La mediana global de intensidad varía mucho dentro de determinadas secuencias. Eso y la apariencia procesada de los MP4 son compatibles con remapeos dinámicos y cambios de escena. Los metadatos disponibles carecen de ajustes de AGC, polaridad e información radiométrica suficiente para distinguir ambas causas.

En 2/3 aparecen focos rodeados de terreno brillante y cajas con componentes claros y oscuros. La caída de la mediana describe el contenido de la caja y su entorno. Con los percentiles altos y las muestras disponibles, la evidencia no justifica invertir series completas. Los JPEG alineados también muestran bordes negros de registro en algunas secuencias. Eso puede influir en histograma y contraste cerca de los bordes. **A2 queda pendiente como perfil de entrenamiento.** La inversión se mantiene como perturbación sintética de robustez. Ninguna transformación consulta cajas, nombres de video ni metadatos de cámara para procesar una imagen.

Los histogramas y las vistas de las muestras se generan localmente con la auditoría. [Percentiles por clase](representation/box_thermal_percentiles.csv) · [Metadatos y resúmenes](representation/metadata.json)

## Perfiles y comparación

| Perfil | Representación térmica | Hipótesis y limitación |
|---|---|---|
| A0 | Gris original en [0,1] | Control para M5 con el protocolo nuevo. |
| A1 | Solo en train, ganancia 0,85–1,15, contraste 0,8–1,2, desplazamiento de intensidad ±0,08, gamma 0,8–1,25 | La variación puede reducir dependencia del tono. El recorte a [0,1] puede saturar señal. Validación e inferencia usan el mismo gris de A0. |
| A2 | Inversión aleatoria pendiente | Los datos aún no sustentan su uso como perfil de entrenamiento. `invert` en evaluación mide sensibilidad a una transformación sintética definida. |
| A3 | Contraste local firmado `(T − media) / (desviación + 0,02)` | Puede atenuar cambios locales de fondo y nivel global. Conserva el signo y pierde información de nivel absoluto. |
| A4 | Valor absoluto de A3 | Invariante a inversión ideal `1-T`. Pierde el signo, por lo que puede destacar regiones frías, calientes y contornos por igual. |

A3/A4 se comparan con ventanas 15, 31 y 63 píxeles a 640 × 640, elegidas para cubrir escalas por debajo, alrededor y por encima del ancho mediano de muchas cajas de fuego. Se calcula la media separable en FP32, con borde replicado, desviación de población, recorte a 3 unidades de contraste y salida de un canal en [0,1]. Se conserva RGB píxel a píxel y el padding queda intacto. El cálculo toma los píxeles reales según el letterbox, y los bordes negros ya presentes en la imagen original pueden seguir influyendo.

La comparación conserva el reparto, M5 con concatenación en P2, resolución 640, las tres clases, el peso COCO local, semilla 42, lote 2 y SGD con LR inicial 0,001, sin warmup. Cada piloto de 10 épocas realiza 44.190 actualizaciones. El archivo `best.pt` se selecciona por AP50–95 de fuego en el video 1. Los CSV incluyen AP y recall por clase. Para elegir entre pilotos se compara además el AP50 de fuego, recall de fuego pequeño, recall máximo con precisión ≥70 %, y el punto con hasta 128 falsos positivos de fuego en 1.623 pares, unas 7,89 por 100 fotogramas. Reportar precisión y recall de humo y persona y los conteos que los sustentan. La selección de umbrales opera solamente en video 1 y usa coincidencia por clase a IoU 0,50. Este video contiene fuego en todos sus fotogramas, por lo que el conteo describe detecciones incorrectas o duplicadas en esa secuencia. Una escena enteramente negativa hace falta para medir falsas alarmas operativas en ausencia de fuego.

## Resultados de las pruebas cortas

Pasaron 17 pruebas unitarias. Los ocho perfiles entrenables, contando cada ventana, completaron un paso de optimización en CUDA y la recarga del checkpoint. El camino completo de guardado se verificó con una sonda de una época sobre cuatro pares. La salida del cuarto canal conservó cuatro canales totales, RGB exacto, los píxeles de padding y las etiquetas. El smoke test mide integración de código.

La siguiente tabla usa los 1.623 pares del video 1 y los pesos congelados de M5. Probar A3/A4 sobre pesos entrenados con gris crudo mide sensibilidad al cambio de representación. El rendimiento con pesos entrenados desde COCO para cada perfil queda por medir.

| Entrada o perturbación | AP50 fuego | AP50–95 fuego | Recall fuego a precisión ≥70 % | Recall pequeño con ≤128 FP | AP50 persona | AP50 humo |
|---|---:|---:|---:|---:|---:|---:|
| A0 limpio | 48,34 % | 12,07 % | 49,35 % | 2,35 % | 32,86 % | 0,16 % |
| A0 fotométrico | 47,35 % | 11,79 % | 46,21 % | 2,21 % | 32,44 % | 0,14 % |
| A0 inversión sintética | 45,29 % | 10,40 % | 44,36 % | 2,35 % | 32,53 % | 0,17 % |
| A3 15 | 24,99 % | 5,11 % | 8,93 % | 1,03 % | 31,21 % | 0,09 % |
| A3 31 | 34,88 % | 8,59 % | 20,15 % | 3,09 % | 31,31 % | 0,10 % |
| A3 63 | 43,86 % | 9,81 % | 37,28 % | 4,71 % | 31,02 % | 0,14 % |
| A4 15 | 15,07 % | 2,62 % | 0,12 % | 0,00 % | 20,42 % | 0,14 % |
| A4 31 | 25,02 % | 4,89 % | 4,74 % | 0,59 % | 19,95 % | 0,19 % |
| A4 63 | 24,06 % | 4,70 % | 5,18 % | 0,15 % | 18,04 % | 0,50 % |

A3–63 recuperó 32 de 680 cajas pequeñas con 127 falsos positivos, frente a 16 con 128 en A0, y cayó en AP de fuego y en recall total a precisión fija. Es un candidato para entrenamiento, con resultados mixtos. A4 perdió AP de persona en las tres escalas y mucho recall de fuego a precisión fija. Los AP de humo son escasos en todas las condiciones y no permiten afirmar que se conserve su capacidad de detección. [Resultados y conteos](frozen_summary.csv)

El benchmark usa FP32, M5 fusionado, batch 1, 20 calentamientos y 100 mediciones en la GTX 1650. Incluye decodificación y normalización de los archivos locales, perfil térmico, red y NMS. A0 obtuvo 13,30 ms de mediana total. A3/A4 añadieron entre 0,82 y 1,39 ms de preprocesamiento térmico y obtuvieron entre 14,08 y 14,70 ms de mediana total. A1 mantiene la ruta de A0 al inferir. M5 tiene 2.597.321 parámetros y aproximadamente 6,746 GFLOPs de red según el perfilador de PyTorch. Son conteos de operadores soportados. El costo de la transformación térmica se mide por separado en tiempo. [Latencia](cost/efficiency.json) · [FLOPs de red](cost/network_flops.json)

## Comandos

Primero correr A0, A1 y A3 con ventana 63 como piloto. Completar las ventanas 15 y 31 de A3 y las escalas de A4 con el mismo presupuesto si la primera comparación justifica el costo. Cada comando crea su propia corrida. Omitir `--epochs` para ejecutar un paso y validar la integración.

```bash
conda activate ia
python -m experiments.thermal_profiles --profile a0 --epochs 10 --device 0
python -m experiments.thermal_profiles --profile a1 --epochs 10 --device 0
python -m experiments.thermal_profiles --profile a3 --window 63 --epochs 10 --device 0
python -m experiments.thermal_profiles --profile a4 --window 31 --epochs 10 --device 0
```

La evaluación recupera el perfil de la corrida y mide limpio, una perturbación fotométrica fija e inversión sintética. Usar un destino nuevo cada vez.

```bash
python -m experiments.thermal_profiles --evaluate runs/m5_thermal_profiles/<corrida>/weights/best.pt --output reports/thermal_protocol/<evaluacion> --device 0
python -m experiments.thermal_profiles --benchmark runs/m5_thermal_profiles/<corrida>/weights/best.pt --output reports/thermal_protocol/<latencia> --device 0
```

Para inferencia externa, conservar `stage.json` junto a los pesos y aplicar
`src.thermal_profiles.process_batch` al lote RGB–T normalizado con la geometría
de letterbox, antes de llamar a la red. El checkpoint conserva la arquitectura
y los pesos. El preprocesamiento de A3/A4 reside en el cargador de inferencia.

## Fusión espacial adaptativa después de seleccionar una representación

Propuesta sobre M5. En P2, con mapas `R,T` de 32 canales, aprender un único mapa espacial `g = sigmoid(Conv1x1(concat(R,T)))`. Alimentar la proyección existente con `concat(2gR, 2(1−g)T)`. Inicializar el kernel y el sesgo a cero para reproducir el M5 de partida con `g=0,5` en cada píxel.

El prototipo aislado añadió 65 parámetros y el perfilador pasó de 6,7462 a 6,7512 GFLOPs. Se comprobó igualdad exacta de la salida inicial con A0 y A3–63 sobre las muestras de la comprobación. El bloque recibió gradientes, actualizó pesos y pasó la recarga del checkpoint en la prueba de un paso. En 120 mediciones intercaladas a batch 1, con la compuerta neutra, la mediana total pasó de 13,36 a 13,58 ms en A0 y de 14,75 a 14,91 ms en A3–63. La evaluación de calidad y latencia con la compuerta entrenada sigue pendiente. [Benchmark del prototipo](spatial_prototype/comparison.json)

Ablación de cuatro variantes con el mismo protocolo. Contrastar M5+A0, M5+representación elegida, M5 adaptativo+A0 y M5 adaptativo+representación elegida. Evaluar sus efectos aislados y su interacción. Cuando una representación conserve el rendimiento de las clases prioritarias y mejore bajo el presupuesto de falsos positivos, repetir los dos tratamientos ganadores añadiendo `--fusion spatial` al mismo comando. Congelar el modelo, la representación y los umbrales antes de evaluar un nuevo evento independiente.

FireMan-UAV-RGBT es un candidato externo documentado con 20 videos pareados de cuatro quemas en Finlandia. Antes de usarlo, verificar correspondencia espacial RGB–T y semántica y cobertura de cajas de fuego, humo y persona. Reservar eventos completos y reportar solo las clases con anotaciones verificadas. [Ficha de autores en Zenodo](https://zenodo.org/records/13732947)

## Lanzar y comparar la matriz

Desde la raíz del repositorio, con el entorno `ia` activo, lista los ocho comandos comparables con `python -m experiments.thermal_matrix list`. El listado no inicia ninguna corrida. Para comenzar con A1 y el contraste local firmado de 63 píxeles, ejecuta un comando a la vez.

```bash
python -m experiments.thermal_matrix train a1 --epochs 10 --device 0
python -m experiments.thermal_matrix train a3-w63 --epochs 10 --device 0
```

El comando `train a0` crea una referencia nueva. Si ya tienes un A0 de 10 épocas del mismo protocolo y con `complete.json`, puedes comparar directamente esa carpeta con los demás pilotos. El subcomando `smoke` acepta los mismos perfiles y verifica un paso de optimización. Puedes indicar `--weights` con tu copia local de YOLO11n COCO y debes usar los mismos pesos en toda la comparación. A2 se mantiene pendiente de evidencia de polaridad.

Cada entrenamiento guarda las métricas de validación por época en `results.csv` y deja `weights/best.pt` y `weights/last.pt` en su carpeta bajo `runs/m5_thermal_profiles/`. El comparador toma corridas completas, incluida la referencia A0, y verifica pesos iniciales, datos, configuración, entorno y presupuesto de actualizaciones. Usa rutas a carpetas de corrida. `evaluate` y `benchmark` generan salidas adicionales en subcarpetas nuevas del entrenamiento.

```bash
python -m experiments.thermal_matrix evaluate "$CORRIDA" --device 0
python -m experiments.thermal_matrix benchmark "$CORRIDA" --device 0
python -m experiments.thermal_matrix compare "$CORRIDA_A0" "$CORRIDA_A1" "$CORRIDA_A3" \
  --output reports/thermal_protocol/comparacion_piloto
```

`compare` genera `metrics.csv` con las métricas limpias y las perturbaciones disponibles, `latency.csv` cuando hay benchmarks y `protocol.json` con los criterios y las mediciones pendientes. La latencia se reporta con la ruta de inferencia de cada perfil. A1 usa la misma representación de inferencia que A0.

Después de elegir el tratamiento usando el video 1, ejecuta `python -m experiments.thermal_matrix list --adaptive-treatment a3-w63`, sustituyendo el perfil del ejemplo por el elegido. El listado emite los dos comandos adicionales con la compuerta espacial. Para aislar los efectos, pasa a `compare` las cuatro carpetas de la ablación y agrega `--adaptive-treatment a3-w63` con el mismo perfil. `protocol.json` incluye el efecto de cada cambio y su interacción, en las unidades originales de cada métrica.

## Resultados de los pilotos completos

A0, A1 y A3–63 completaron 10 épocas y 44.190 actualizaciones cada uno. La comparación de validación usa los pesos seleccionados por AP50–95 de fuego. Los puntos de recall de fuego pequeño utilizan un presupuesto máximo de 128 falsos positivos sobre los 1.623 pares del video 1.

| Perfil | Época de best.pt | AP50 fuego | AP50–95 fuego | Cajas de fuego pequeño recuperadas |
|---|---:|---:|---:|---:|
| A0 | 10 | 48,34 % | 12,07 % | 16/680 |
| A1 | 1 | 60,72 % | 13,96 % | 104/680 |
| A3–63 | 1 | 53,31 % | 14,10 % | 0/680 |

[Validación por perfil](validation/metrics.csv) · [Historial por época](validation/epochs.csv) · [Criterios y presupuesto](validation/protocol.json)

En la evaluación exploratoria de 760 pares del video 9, A0, A1 y A3–63 obtuvieron AP50 de fuego de 33,39 %, 21,42 % y 15,13 %, respectivamente. A3–63 obtuvo 12,93 % de mAP50 de fuego y persona. A confianza 0,25 e IoU 0,50, tuvo 54 falsos positivos de fuego y acertó 0 de las 204 cajas pequeñas. Los umbrales y checkpoints permanecieron fijados antes de la evaluación. [Comparación de los 15 checkpoints](video9_comparison.csv) · [Resultados de A3–63 en el video 9](../video9_a3_w63/summary.json)
