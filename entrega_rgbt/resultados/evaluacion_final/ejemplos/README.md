# Ejemplos de detección del M6

[Evaluación final](../README.md)

Ejemplos del checkpoint de la época 8. Cada figura muestra las etiquetas revisadas en RGB, el canal térmico y las predicciones en RGB. Se muestran predicciones desde 0,25 de confianza. Se cuenta una coincidencia cuando la clase es la misma y el IoU de la caja es al menos 0,50, con asignación uno a uno.

| Caso | Fotograma | Coincidencias | Omisiones | Predicciones sin coincidencia |
|---|---|---:|---:|---:|
| Validación · fuego detectado | [video1_frame_00254](acierto_fuego_video1.jpg) | 1 | 0 | 0 |
| Validación · persona detectada | [video1_frame_01490](acierto_persona_video1.jpg) | 2 | 0 | 0 |
| Prueba · fuego detectado | [video5_frame_00807](acierto_fuego_video5.jpg) | 2 | 0 | 0 |
| Prueba · persona detectada | [video5_frame_01802](acierto_persona_video5.jpg) | 2 | 0 | 0 |
| Validación · fuego omitido | [video1_frame_02810](omision_fuego_video1.jpg) | 0 | 2 | 1 |
| Prueba · personas omitidas | [video5_frame_01375](omision_persona_video5.jpg) | 0 | 3 | 0 |
| Prueba · predicción sin coincidencia | [video5_frame_00357](falso_positivo_video5.jpg) | 0 | 0 | 2 |

## Validación · fuego detectado

![Validación · fuego detectado, video1_frame_00254](acierto_fuego_video1.jpg)

## Validación · persona detectada

![Validación · persona detectada, video1_frame_01490](acierto_persona_video1.jpg)

## Prueba · fuego detectado

![Prueba · fuego detectado, video5_frame_00807](acierto_fuego_video5.jpg)

## Prueba · persona detectada

![Prueba · persona detectada, video5_frame_01802](acierto_persona_video5.jpg)

## Validación · fuego omitido

![Validación · fuego omitido, video1_frame_02810](omision_fuego_video1.jpg)

## Prueba · personas omitidas

![Prueba · personas omitidas, video5_frame_01375](omision_persona_video5.jpg)

## Prueba · predicción sin coincidencia

![Prueba · predicción sin coincidencia, video5_frame_00357](falso_positivo_video5.jpg)
