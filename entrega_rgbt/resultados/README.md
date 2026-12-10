# Resultados

El checkpoint principal es **M6 época 8**, elegido por el mAP50–95 de ambas clases en validación. El entrenamiento histórico procesó 422 pares durante 10 épocas, con **592,4 s** de duración total y **695,3 MB** de memoria GPU asignada en el pico.

| Evaluación | Pares | Fuego AP50 | Fuego AP50–95 | Fuego recall | Persona AP50 |
|---|---:|---:|---:|---:|---:|
| [Video 1, validación](m6_final/validation_summary.json) | 1.623 | 38,6 % | 9,0 % | 48,2 % | 36,9 % |
| [Video 3, reservado en la corrida inicial](video3_reservado/summary.json) | 116 | 37,4 % | 12,7 % | 42,5 % | 2,2 % |
| [Video 3, visto por el modelo final](video3_visto/summary.json) | 116 | 85,2 % | 44,3 % | 85,0 % | 59,4 % |
| [Video 5, fotogramas excluidos y anotaciones revisadas](video5_revision_final/summary.json) | 159 | 64,1 % | 26,6 % | 62,9 % | 0,0 % |

Las filas del video 3 evalúan dos checkpoints sobre los mismos fotogramas. En el video 5 se evaluaron fotogramas excluidos de la corrida, dentro de una secuencia con presencia en su entrenamiento histórico. Las dos personas anotadas en esa evaluación quedaron sin detectar a confianza 0,25. Los tamaños de fuego y las falsas alarmas están en `fire_by_size.json` en cada carpeta.

![Comparación de los resultados de fuego](comparacion_fuego.png)

## Curvas y experimentos anteriores

- [Curvas de M6 final](m6_final/results.png) · [Historial por época](m6_final/results.csv) · [Matriz de confusión](m6_final/confusion_matrix.png)
- [M6 sin video 3](m6_sin_video3/) · [Ajuste de cinco épocas](m6_ajuste_5_epocas/)
- [Prueba por recortes en validación](recortes_video1/comparison.json) · [Prueba por recortes en video 3](recortes_video3/comparison.json)
- [Experimentos anteriores y auditoría de modalidades](experimentos_anteriores/)
- [Historial de seis canales en el reparto 70/30](referencia_6_canales/). EF_FIXED3 obtuvo **90,33 % mAP50 y 55,92 % mAP50–95**. Baseline2 obtuvo **91,30 % mAP50 y 57,03 % mAP50–95**.

## Inferencia local

GTX 1650, M6 en FP32, 60 pares del video 5 a partir del segundo 30 y salto de 3. Se excluyeron los primeros cinco pares por calentamiento.

| Etapa | Media | P95 |
|---|---:|---:|
| Homografía | 1,33 ms | 1,83 ms |
| Preparación del tensor | 4,18 ms | 5,54 ms |
| Inferencia | **9,91 ms** | **9,96 ms** |
| NMS y copia | 0,79 ms | 0,94 ms |
| Total por par | **28,96 ms** | **34,37 ms** |

El total incluye lectura de los MP4, registro, preparación, inferencia, posprocesamiento y dibujo. Equivale a **34,5 pares procesados por segundo** sin la espera de reproducción. [Medición original](inferencia_video5.json)
