# Instrucciones para Codex — Proyecto RGBT-3M / YOLO11n

## Fuente de contexto

**Leer primero [`PROJECT_CONTEXT.md`](PROJECT_CONTEXT.md) y respetar sus prioridades, definiciones y protocolo experimental.** El documento contiene objetivos, cambios respecto de `VM_Project_v1.pdf`, bibliografía, métricas y fases.

## Objetivo vigente

Estudiar **YOLO11n con fusión temprana RGB (3) + térmica (1) = 4 canales** para detectar `smoke`, `fire` y `person`. Comparar baseline RGB, térmico, EF, EF+ECA y EF+Coordinate Attention en calidad de detección y eficiencia para una futura aplicación UAV.

**Mantener intactas las arquitecturas M0–M4.** ECA y Coordinate Attention son variantes separadas. Los experimentos de fusión media, CPCA y PPAS tienen sus propias entradas. La homografía y M-RIFT quedan fuera de esta fase. FP16/INT8 se estudian después de validar los baselines.

## Secuencia obligatoria

1. Inspeccionar el código y la estructura del dataset existentes; no inventar rutas ni clases.
2. Auditar pares RGB/T, canales térmicos, etiquetas —especialmente humo—, grupos por video y archivos inválidos.
3. Crear manifiestos train/val/test sin fuga entre videos cuando sea viable. El 30 % del paper se llama **validación**, no test externo.
4. Validar DataLoader 4 canales, transformaciones geométricas sincronizadas y salida de tres clases.
5. Preparar/entrenar baseline **YOLO11n-EF 4ch** antes de ECA o CA. También preparar RGB y térmico.
6. Insertar **un solo ECA** o **un solo Coordinate Attention**, inicialmente en P3 del Neck, respetando el grafo real y las tres escalas de detección.
7. Evaluar Recall/AP **por clase**, fuego pequeño, mAP global, latencia batch=1, memoria pico, FLOPs y parámetros.
8. Optimizar finalistas con FP16/INT8 cuando sea viable; no activar poda, SimAM ni otros experimentos P2 sin indicación.

## Reglas de trabajo

- Los resultados del artículo **no** son los resultados de este repositorio; no inventar métricas, gráficas o tablas llenas.
- Preservar el dataset, etiquetas y archivos originales. No sobrescribir ni borrarlos.
- Trabajar con ambiente aislado; registrar versión de Python, Ultralytics, PyTorch, CUDA, GPU, semilla, split y configuración.
- No iniciar descargas grandes ni entrenamientos largos sin autorización explícita del usuario.
- Mantener cada experimento reproducible y configurable; guardar logs, checkpoint y metadata.
- Verificar salida con pruebas cortas (`smoke test`) antes de iniciar entrenamiento.
- No asumir soporte multicanal ni exportabilidad de módulos personalizados sin probarlo.
- Reportar bloqueos, inconsistencias de etiquetas, limitaciones del split y fallos de exportación, sin ocultarlos.
- No afirmar velocidad real de UAV si solo se ha medido en un ordenador.
- Antes de editar, explicar qué archivos cambiarás y por qué; al terminar, resumir modificaciones y pruebas ejecutadas.

## Fase vigente de transferencia

Usar `configs/split_transfer.json` para M2-P0 a M2-P5 y preservar las
configuraciones, las arquitecturas y las corridas históricas. El video 9
queda completamente reservado. Mantener separadas las etiquetas y las
etapas de los cuatro datasets. `foco_caliente_candidato` de IGNITE es una
clase auxiliar propia.

Ejecutar la preparación y las pruebas cortas antes de lanzar una corrida
larga. Registrar condiciones finales iguales para las comparaciones P0–P5
y contabilizar el presupuesto auxiliar de cada estrategia. Iniciar
entrenamientos largos de forma controlada, una estrategia a la vez.
