# Sustentación del proyecto

[Inicio](../README.md) · [Arquitectura](ARQUITECTURA.md) · [Resultados](resultados/README.md)

Propuesta de exposición de aproximadamente 12–15 minutos. Priorizar el modelo final, su funcionamiento y la evidencia experimental.

| Diapositiva | Contenido | Tiempo |
|---|---|---:|
| 1. Problema | Detección de incendios desde imágenes aéreas y restricciones de cómputo | 1 min |
| 2. RGB y térmica | Información complementaria: contexto visual y focos de calor | 1 min |
| 3. Antecedentes | RGBT-3M, FLAME2 y fusión multimodal; explicar la diferencia con el artículo de referencia | 1 min |
| 4. Datos | Pares alineados, clases fuego/persona, revisión de etiquetas y separación por secuencia | 1,5 min |
| 5. Evolución del modelo | De RGB y fusión temprana a fusión intermedia y CPCA (M0–M7, sin detallar corridas descartadas) | 1 min |
| 6. Arquitectura M6 | Dos ramas hasta P2, concatenación, CPCA en P3, detección multiescala; 2,61 M parámetros | 2 min |
| 7. Entrenamiento | Transferencia COCO, 422 pares históricos, 10 épocas; mejor checkpoint en época 8 | 1 min |
| 8. Resultados | Validación por secuencia, evaluación de fotogramas excluidos y métricas de fuego | 2 min |
| 9. Demo y latencia | Homografía, detecciones sobre video, 9,91 ms inferencia y 34,5 pares/s totales | 2 min |
| 10. Conclusiones | Logros, limitaciones y próximos pasos | 1 min |

## Material para las diapositivas

- Diagrama: [arquitectura](ARQUITECTURA.md).
- Gráficas: [entrenamiento](resultados/m6_final/results.png), [matriz de confusión](resultados/m6_final/confusion_matrix.png), [PR](resultados/m6_final/BoxPR_curve.png).
- [Métricas finales y gráficas para la presentación](resultados/evaluacion_final/README.md) · [Latencia](resultados/README.md).
- [Comparación de experimentos anteriores](resultados/experimentos_anteriores/README.md).
- [Tabla de los tres experimentos para el informe](resultados/comparacion_tres_experimentos.md).
- [Script ejecutable del entrenamiento M6](entrenar_m6.py).
- Demo: ejecutar el comando indicado en [reproducción](README.md).

## Mensaje central

El proyecto implementa y evalúa un detector multimodal compacto, con registro RGB–T, fusión de características y atención CPCA, capaz de procesar videos grabados a 34,5 pares/s en una GTX 1650. La detección de incendios pequeños y la generalización a nuevas secuencias permanecen como limitaciones.

Mostrar el AP50 de fuego de 38,78 % en los 150 pares de validación revisada y de 63,68 % en los 180 pares del test ampliado. El test reúne fotogramas reservados de una secuencia parcialmente vista. El checkpoint se mantuvo fijo durante la revisión de etiquetas.
