# Evaluación final del M6

[Inicio](../../../README.md) · [Arquitectura](../../ARQUITECTURA.md) · [Resultados y latencia](../README.md)

El checkpoint final corresponde a la época 8 de la corrida original. Se seleccionó por el mAP50–95 global en el video 1. Las cifras siguientes corresponden al mismo checkpoint, evaluado sin aumentos.

| Conjunto | Pares | Cajas de fuego | Cajas de persona | mAP50 global | mAP50–95 global | AP50 fuego | Recall fuego | AP50 persona | Recall persona |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Entrenamiento | 422 | 766 | 544 | 79,66 % | 44,99 % | 84,39 % | 77,28 % | 74,93 % | 62,13 % |
| Validación revisada · video 1 | 150 | 150 | 153 | 39,76 % | 16,32 % | 38,78 % | 48,67 % | 40,74 % | 40,32 % |
| Prueba ampliada · video 5 | 180 | 325 | 12 | 50,26 % | 16,05 % | 63,68 % | 69,85 % | 36,84 % | 25,00 % |

El entrenamiento usó 400 pares de RGBT-3M y 22 de FLAME2-DT. Para la validación revisada se submuestreó el video 1 en 160 intervalos temporales y se conservaron sus 150 fotogramas verificados. La evaluación del video 5 combina los 159 pares revisados iniciales y 21 pares adicionales revisados para aumentar la cobertura de personas. Las 12 cajas de persona están en 6 fotogramas. Los fotogramas evaluados del video 5 se excluyeron del entrenamiento y pertenecen a una secuencia parcialmente vista. [Conteos de la prueba](conteos.json)

![Métricas del M6 por conjunto](metricas_m6_final.png)

[Gráfica en PDF](metricas_m6_final.pdf) · [Métricas del checkpoint final](metricas_finales.csv)

[Ejemplos de aciertos, omisiones y falsos positivos](ejemplos/README.md)

## Curvas por época

Las primeras 10 épocas corresponden a la corrida original. Las 20 siguientes corresponden a la prueba de ajuste iniciada desde el último checkpoint original. La versión revisada y la versión anterior de validación usan los mismos 150 pares para comparar las etiquetas. La curva de prueba usa los 180 pares y se reporta como evidencia exploratoria.

[Curva de fuego](curvas_fire.png) · [Curva de persona](curvas_person.png) · [Curva global](curvas_global.png) · [Pérdidas de entrenamiento](perdidas_entrenamiento.png)

[CSV por época y conjunto](metricas_por_epoca.csv) · [CSV del video 5 ampliado y de los 21 pares adicionales](metricas_video5.csv)
