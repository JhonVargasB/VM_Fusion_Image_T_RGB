# Experimentos anteriores de detección RGB–T

[Inicio](../../../README.md) · [Resultados del modelo final](../README.md) · [Métricas completas en CSV](metricas.csv)

Los resultados de las tablas están en porcentajes. AP50 y AP50–95 se refieren a la clase fuego cuando aparece indicado. mAP promedia las clases de cada protocolo. El recall es el punto de operación reportado por el evaluador.

## Entrenamiento con RGBT-3M y transferencia desde D-Fire

Se comparó un detector YOLO11n de cuatro canales con fusión temprana. Los dos controles se ajustaron directamente en RGBT-3M. La variante de transferencia se preentrenó durante 10 épocas en D-Fire y luego se ajustó 10 épocas en RGBT-3M. El control sin aumentos adicionales completó 10 épocas y se evaluó con su checkpoint de la época 10. El control con aumentos moderados completó 17 épocas y se evaluó con el checkpoint de la época 6. La etapa de ajuste después de D-Fire usó el checkpoint de la época 10.

En RGBT-3M, el entrenamiento usó 8.837 pares de los videos 2, 3, 4, 5, 8 y 10. Se usó resolución de 640, batch de 2, SGD y tasa de aprendizaje inicial de 0,001 en las tres corridas de ajuste. El video 1 se reservó para validación y el video 9 para evaluación exploratoria. Para comparar estos checkpoints se usó inferencia sin aumentos, tamaño 640, confianza mínima de 0,001 y umbral de IoU de 0,7 en NMS.

### Validación en el video 1 · 1.623 pares

| Entrenamiento | mAP50 global | mAP50–95 global | Recall global | AP50 fuego | AP50–95 fuego | Recall fuego |
|---|---:|---:|---:|---:|---:|---:|
| Solo RGBT-3M, sin aumentos adicionales | 24,97 % | 8,22 % | 33,32 % | 41,53 % | 10,27 % | **54,16 %** |
| Solo RGBT-3M, con aumentos moderados | **32,14 %** | **11,26 %** | 22,60 % | **62,79 %** | **19,78 %** | 26,40 % |
| D-Fire seguido de ajuste en RGBT-3M | 29,23 % | 9,68 % | 29,56 % | 36,93 % | 8,11 % | 37,03 % |

El promedio global del video 1 incluye humo, fuego y persona. Tras el ajuste desde D-Fire, el AP50 de persona fue 50,66 % y su recall fue 49,65 %.

### Prueba exploratoria en el video 9 · 760 pares

| Entrenamiento | mAP50 global | mAP50–95 global | Recall global | AP50 fuego | AP50–95 fuego | Recall fuego |
|---|---:|---:|---:|---:|---:|---:|
| Solo RGBT-3M, sin aumentos adicionales | 14,71 % | 3,50 % | 21,50 % | 24,64 % | 6,07 % | 37,27 % |
| Solo RGBT-3M, con aumentos moderados | **26,15 %** | **7,02 %** | 28,72 % | **37,87 %** | **10,47 %** | 38,03 % |
| D-Fire seguido de ajuste en RGBT-3M | 11,63 % | 2,35 % | 27,39 % | 18,34 % | 3,94 % | **51,97 %** |
| Solo D-Fire, aplicado directamente a RGBT-3M | — | — | — | 3,51 % | 0,80 % | 9,08 % |

El promedio global del video 9 incluye fuego y persona. El detector aplicado directamente desde D-Fire se evaluó para fuego. A confianza 0,25 e IoU de coincidencia 0,5, el detector ajustado desde D-Fire produjo 582 predicciones de fuego sin coincidencia, frente a 114 del control sin aumentos adicionales y 159 del control con aumentos. Los checkpoints disponibles proceden de presupuestos de entrenamiento distintos.

Con FLAME2-DT e IGNITE se verificaron las etapas de transferencia mediante pruebas técnicas inferiores a una época. El modelo final sí se entrenó con una mezcla de 400 pares de RGBT-3M y 22 de FLAME2-DT. Las métricas de esa corrida corresponden al conjunto combinado.

## Validación histórica con videos compartidos · 3.366 pares

Se reevaluaron tres checkpoints históricos sobre la partición empleada como validación en sus corridas originales. Se utilizó el cargador RGB para el modelo de tres canales y se reconstruyó la entrada térmica para los modelos de seis canales. El promedio incluye humo, fuego y persona.

| Experimento | mAP50 global | mAP50–95 global | Recall global | AP50 fuego | AP50–95 fuego | Recall fuego |
|---|---:|---:|---:|---:|---:|---:|
| YOLO11n entrenado con RGB | 91,29 % | 57,02 % | 85,45 % | 86,64 % | 45,30 % | 80,69 % |
| YOLO11n entrenado con RGB y térmica de seis canales | 89,34 % | 52,94 % | 81,75 % | 87,09 % | 45,28 % | 79,78 % |
| Checkpoint adicional de seis canales | 15,56 % | 8,41 % | 14,85 % | 0,64 % | 0,34 % | 0,32 % |

La cifra histórica de **91,30 % de mAP50** corresponde al checkpoint RGB. El historial del segundo detector registró 90,33 % de mAP50. La reevaluación con la entrada reconstruida obtuvo 89,34 %. La tercera fila corresponde al checkpoint adaptado a seis canales que estaba en la carpeta de la corrida RGB y depende del preprocesamiento reconstruido.

Los ocho videos de validación también aparecen en entrenamiento. De los 3.366 fotogramas de validación, 3.021 (89,8 %) tienen al menos un fotograma de entrenamiento del mismo video a dos índices de distancia o menos.

## Prueba anterior con un video completo reservado

Una corrida de fusión intermedia con atención reservó el video 3 para la prueba. En los 116 pares evaluados obtuvo **19,76 % de mAP50 global**, **6,67 % de mAP50–95 global**, **37,36 % de AP50 de fuego**, **12,71 % de AP50–95 de fuego** y **42,50 % de recall de fuego**. El AP50 de persona fue 2,16 %. Esta corrida usó un checkpoint anterior al modelo final. [Informe de la prueba](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt/resultados/video3_reservado)

## Comparación de anotaciones del video 5 · 159 pares

Se evaluó el mismo modelo final sobre los mismos fotogramas con dos versiones de las etiquetas. Los fotogramas evaluados se excluyeron del entrenamiento y pertenecen a una secuencia parcialmente vista.

| Etiquetas | mAP50 global | mAP50–95 global | AP50 fuego | AP50–95 fuego | Recall fuego | Predicciones de fuego sin coincidencia a confianza 0,25 |
|---|---:|---:|---:|---:|---:|---:|
| Anteriores | 22,87 % | 7,81 % | 45,75 % | 15,62 % | 54,33 % | 233 |
| Revisadas | 32,06 % | 13,32 % | 64,11 % | 26,63 % | 62,89 % | 197 |

El mAP global de esta evaluación promedia fuego y persona. El AP50 de persona fue 0,00 % con ambas versiones. [Evaluación vigente del modelo final](../README.md)
