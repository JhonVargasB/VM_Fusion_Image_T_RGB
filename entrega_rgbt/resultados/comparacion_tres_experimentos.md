# Comparación de los tres experimentos

[Inicio](../../README.md) · [Modelo final](README.md) · [Métricas por clase en CSV](comparacion_tres_experimentos.csv)

En cada experimento se usó el mismo checkpoint para sus diferentes conjuntos. Las cifras de entrenamiento se calcularon pasando los fotogramas de entrenamiento por el checkpoint guardado, con inferencia sin aumentos. Las métricas globales promedian las clases presentes en cada evaluación. El recall corresponde al punto de operación reportado por el evaluador.

| Experimento | Conjunto | Pares | Precisión global | Recall global | mAP50 global | mAP50–95 global | Precisión fuego | Recall fuego | AP50 fuego | AP50–95 fuego |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1. YOLO11n RGB, reparto histórico | Entrenamiento · Reparto histórico | 7.854 | 93,17 % | 88,60 % | 93,90 % | 61,29 % | 90,58 % | 83,91 % | 89,42 % | 49,92 % |
| 1. YOLO11n RGB, reparto histórico | Validación · Fotogramas de videos compartidos | 3.366 | 91,48 % | 85,45 % | 91,29 % | 57,02 % | 90,20 % | 80,69 % | 86,64 % | 45,30 % |
| 2. YOLO11n RGB, separación por video | Entrenamiento · Videos 3, 4, 5 y 10 | 7.542 | 87,96 % | 82,16 % | 87,09 % | 55,43 % | 80,96 % | 72,51 % | 75,08 % | 42,37 % |
| 2. YOLO11n RGB, separación por video | Validación · Video 1 | 1.623 | 38,14 % | 18,38 % | 20,57 % | 7,12 % | 42,42 % | 15,34 % | 17,04 % | 3,87 % |
| 2. YOLO11n RGB, separación por video | Prueba · Videos 2 y 8 | 1.295 | 24,94 % | 17,17 % | 14,68 % | 6,81 % | 4,65 % | 2,62 % | 1,25 % | 0,25 % |
| 2. YOLO11n RGB, separación por video | Prueba exploratoria · Video 9 | 760 | 16,83 % | 15,67 % | 8,76 % | 2,13 % | 0,38 % | 0,53 % | 0,07 % | 0,01 % |
| 3. Modelo final RGB–T | Entrenamiento · RGBT-3M y FLAME2-DT | 422 | 86,48 % | 69,71 % | 79,66 % | 44,99 % | 81,23 % | 77,28 % | 84,39 % | 46,48 % |
| 3. Modelo final RGB–T | Validación · Video 1 | 1.623 | 54,88 % | 42,64 % | 37,75 % | 14,09 % | 53,91 % | 48,18 % | 38,62 % | 9,03 % |
| 3. Modelo final RGB–T | Prueba por fotogramas · Video 5, etiquetas revisadas | 159 | 35,94 % | 31,45 % | 32,06 % | 13,32 % | 71,88 % | 62,89 % | 64,11 % | 26,63 % |

- **Reparto histórico.** Se reevaluó el checkpoint RGB de la época 50. La carpeta original llamada `test` se usó como validación durante el entrenamiento. Los ocho videos de validación también aparecen en entrenamiento y no existe una tercera partición independiente para esa corrida.
- **Separación por video.** Se usó el checkpoint RGB de la época 7. Los videos 2 y 8 forman la prueba de desarrollo y conservan las clases humo, fuego y persona. El video 9 se evaluó aparte, de forma exploratoria y con fuego y persona.
- **Modelo final.** Se usó el checkpoint de la época 8, entrenado con 400 pares de RGBT-3M y 22 de FLAME2-DT para detectar fuego y persona. Los 159 fotogramas evaluados del video 5 quedaron fuera del entrenamiento y pertenecen a una secuencia parcialmente vista. [Curvas, configuración y latencia](README.md)
