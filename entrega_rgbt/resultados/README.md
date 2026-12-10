# Resultados del modelo final M6

[Inicio](../../README.md) · [Arquitectura](../ARQUITECTURA.md) · [Reproducción](../README.md)

[Comparación de experimentos anteriores, validación histórica y separación por video](experimentos_anteriores/README.md)

[Tres experimentos comparados en entrenamiento, validación y prueba](comparacion_tres_experimentos.md)

[Evaluación final con validación revisada y prueba ampliada](evaluacion_final/README.md)

## 1. Entrenamiento

| Configuración | Valor |
|---|---:|
| Inicialización | YOLO11n preentrenado en COCO |
| Pares de entrenamiento histórico | 422 |
| Validación | 1.623 pares (video 1) |
| Tamaño de entrada | 640 × 640 |
| Épocas / mejor checkpoint | 10 / 8 |
| Optimizador / tasa inicial | SGD / 0,001 |
| Batch | 2 |
| Tiempo total | 592,4 s |
| Memoria GPU asignada máxima | 695,3 MB |

[Configuración](m6_final/stage.json) · [Historial por época](m6_final/results.csv) · [Checkpoint](../modelos/m6_final.pt)

![Curvas de entrenamiento](m6_final/results.png)

## 2. Detección

| Evaluación de M6 final | Pares | Fuego AP50 | Fuego AP50–95 | Fuego recall | Persona AP50 |
|---|---:|---:|---:|---:|---:|
| [Validación: video 1](m6_final/validation_summary.json) | 1.623 | 38,6 % | 9,0 % | 48,2 % | 36,9 % |
| [Fotogramas excluidos con etiquetas revisadas](video5_revision_final/summary.json) | 159 | **64,1 %** | **26,6 %** | **62,9 %** | 0,0 % |

En el video 1, las métricas globales son precisión 54,9 %, recall 42,6 %, mAP50 37,75 % y mAP50–95 14,09 %.

Los 159 fotogramas de la segunda fila pertenecen al video 5, una secuencia parcialmente vista durante el entrenamiento. Los fotogramas evaluados quedaron fuera del entrenamiento. La evaluación del subconjunto de 159 pares es el antecedente de la [prueba ampliada de 180 pares](evaluacion_final/README.md). La revisión cambió etiquetas en 85 fotogramas, no el modelo ni las imágenes. Quedaban 129 fotogramas pendientes según el registro de revisión del proyecto. La evaluación no representa una prueba independiente por secuencia ni una evaluación de todos los fotogramas. Las dos personas anotadas no se detectaron.

![Matriz de confusión en validación](m6_final/confusion_matrix.png)

[Curva precisión–recall](m6_final/BoxPR_curve.png) · [Detección por tamaño](m6_final/fire_by_size.json)

## 3. Rendimiento computacional

Medición local en GTX 1650, FP32. Se procesaron 60 pares de video (salto de 3), de los cuales 55 se midieron tras el calentamiento.

| Etapa | Media | P95 |
|---|---:|---:|
| Homografía | 1,33 ms | 1,83 ms |
| Preparación del tensor | 4,18 ms | 5,54 ms |
| Inferencia | **9,91 ms** | 9,96 ms |
| NMS y copia | 0,79 ms | 0,94 ms |
| Total por par | **28,96 ms** | **34,37 ms** |

**34,5 pares/s** de procesamiento completo, incluyendo lectura, registro, preparación, inferencia, posprocesamiento y dibujo, sin espera de reproducción. No se midió en un dron. [Registro de latencia](inferencia_video5.json).

## 4. Alcance y limitaciones

- La detección de fuego pequeño sigue siendo difícil: recall de 21,6 % en validación a confianza 0,25 e IoU 0,5.
- El modelo final no dispone de una prueba independiente por secuencia que haya quedado completamente fuera de selección y entrenamiento. Una corrida anterior con video 3 reservado obtuvo 37,4 % AP50 de fuego y se conserva como evidencia histórica; no corresponde al checkpoint final.
- El manifiesto publicado tiene 419 pares, frente a los 422 de la corrida histórica. No se afirma reproducción exacta del entrenamiento.
- El modelo se eligió para la entrega, no por superioridad demostrada sobre todos los diseños. La generalización requiere más datos independientes.
- No se comparan directamente las cifras con RGBT-3M ni las corridas históricas de seis canales, debido a sus diferentes protocolos y clases.

<details>
<summary>Evaluaciones y experimentos anteriores</summary>

[Archivo de resultados](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt/resultados) · [Video 3 reservado](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt/resultados/video3_reservado) · [Revisión anterior de etiquetas](https://github.com/JhonVargasB/VM_Fusion_Image_T_RGB/tree/archivo-desarrollo/entrega_rgbt/resultados/video5_revision_anterior).

</details>
