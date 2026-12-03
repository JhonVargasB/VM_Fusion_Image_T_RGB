# Contexto, decisiones y plan experimental — Visión de Máquina / RGBT-3M

> **Estado:** propuesta de trabajo y especificación de implementación; **NO** es un reporte de experimentos ejecutados.\
> **Fecha de revisión:** 25 de noviembre de 2026.\
> **Proyecto:** detección de fuego, humo y personas con YOLO11n y fusión temprana RGB–térmica, con énfasis en precisión, latencia y memoria para una posible aplicación UAV.\
> **Fuentes de partida:** `VM_Project_v1.pdf` (propuesta original), Zhang, Rui y Song (2025), *A UAV-Based Multi-Scenario RGB-Thermal Dataset and Fusion Model for Enhanced Forest Fire Detection* (RGBT-3M), y referencias de la sección [Bibliografía](#12-bibliografía-priorizada).

## Cómo usar este documento

- **Investigadores:** usarlo como guía de objetivos, protocolo, actividades y criterios de evaluación.
- **Codex / asistentes de código:** leer este documento **antes** de proponer cambios, crear scripts o entrenar. Las reglas operativas de la raíz están resumidas en [`AGENTS.md`](AGENTS.md).
- **Convención de estado:** `CONFIRMADO` = indicado en fuentes o propuesta; `PENDIENTE DE VERIFICAR` = requiere inspección de los archivos reales; `PROPUESTO` = decisión experimental, aún no ejecutada; `OPCIONAL` = fuera del camino crítico.
- **Regla principal:** jamás registrar valores de métricas como resultados si no existen archivos de evaluación que los respalden. Los resultados publicados **no son** resultados propios y los ejemplos numéricos no son metas demostradas.

---

## 1. Resumen ejecutivo: qué cambia respecto de `VM_Project_v1.pdf`

### 1.1 Propuesta original — confirmada en el documento

La propuesta inicial planteaba entrenar YOLO11n con RGBT-3M y comparar:

1. RGB, tres canales.
2. Térmico, un canal.
3. Early Fusion (EF) RGB + térmico, **cuatro canales**.
4. EF RGB + térmico representado en **seis canales** (RGB + TTT).

El objetivo principal era estudiar si eliminar los dos canales térmicos aparentemente duplicados mejoraba el costo computacional. Incluía detección de `smoke`, `fire`, `person`; transferencia de aprendizaje; métricas de detección y eficiencia. No incluía captura nueva, homografías, integración a UAV ni pruebas de vuelo.

### 1.2 Decisión actual — propuesta

**Conservar EF RGB-T de cuatro canales como línea base, pero cambiar el aporte central de «4 frente a 6 canales» a «atención ligera + comparación rigurosa de precisión y eficiencia».**

| Aspecto | Antes | Ahora |
|---|---|---|
| Pregunta central | ¿Ahorramos recursos con 4 en vez de 6 canales? | ¿ECA o Coordinate Attention mejoran fuego/humo lo suficiente para justificar el costo en YOLO11n-EF? |
| Modelo base | YOLO11n-EF de 4 canales | **Se mantiene** |
| Clases | Humo, fuego, persona | **Se mantienen las tres**; fuego/humo son prioritarias |
| Innovación evaluada | Eliminar canales térmicos repetidos | Comparar atención ligera y relación detección–latencia–memoria |
| 6 canales | Comparación central | **Control opcional** |
| CPCA/PPAS | No estaban implementados | **No implementarlos** en el camino crítico: diseñados para otro nivel de complejidad y/o fusión intermedia |
| ECA-Net | No | **Sí, variante central** |
| Coordinate Attention (CA) | No | **Sí, segunda variante central** |
| SimAM | No | Opcional |
| FP16/INT8 | No era central | Evaluar en modelos finalistas y hardware compatible |
| Poda estructurada | No | Opcional y posterior; **no confundir ponderación de canales con eliminación real** |
| Homografía/M-RIFT | Solo referencia futura | Fuera de alcance: se usarán pares ya registrados |
| Evaluación | Solo métricas agregadas y costo | Añadir métricas por clase, tamaño de fuego, test por secuencia, memoria pico y latencia p95 |

**Principio de diseño:** si EF sin atención logra un equilibrio mejor, debe poder ser el resultado final. **No se debe forzar la inclusión de ECA o CA.**

---

## 2. Título, problema, hipótesis y objetivos

### Título provisional

**Detección eficiente de fuego y humo mediante YOLO11n con fusión temprana RGB–térmica y mecanismos de atención ligera para aplicaciones UAV.**

### Pregunta principal

> ¿Qué mecanismo de atención ligera —ECA-Net o Coordinate Attention— ofrece el mejor compromiso entre detección de fuego/humo y costo de inferencia al añadirse a YOLO11n con fusión temprana RGB–térmica?

### Preguntas secundarias

- ¿Cuánto contribuye la modalidad térmica frente a RGB por separado, **para cada clase**?
- ¿Mejora ECA o CA el **recall de fuego y humo** y la detección de **fuego pequeño**?
- ¿El posible incremento de mAP/recall justifica cambios de **latencia**, **memoria pico** y operaciones?
- ¿FP16 o INT8 reducen recursos sin un deterioro relevante de la detección?
- ¿Qué limitaciones existen para desplegar el modelo posteriormente en hardware de UAV?

### Hipótesis de trabajo — **no están probadas**

- **H1:** la fusión RGB–T puede aportar beneficios frente a RGB o térmica por separado; **el efecto puede variar entre fuego, humo y persona**.
- **H2:** ECA o CA pueden mejorar alguna métrica crítica con un costo adicional reducido; **pueden no hacerlo**.
- **H3:** el modelo más preciso no tiene por qué ser el más eficiente ni el más conveniente para UAV.
- **H4:** una optimización de precisión numérica puede reducir tamaño/memoria/latencia **solo si el backend y el hardware la soportan**.

### Objetivo general

Diseñar, entrenar y evaluar variantes ligeras de YOLO11n con fusión temprana RGB–térmica para detectar fuego, humo y personas, comparando atención eficiente y técnicas de optimización en términos de calidad de detección, memoria y latencia.

### Objetivos específicos

1. Auditar RGBT-3M: pares, etiquetas, canales térmicos, rangos de intensidades y procedencia por video.
2. Preparar conjuntos de entrenamiento, validación y prueba independientes **por secuencia** siempre que el dataset permita identificarlas.
3. Entrenar YOLO11n-RGB, YOLO11n-T y YOLO11n-EF como referencias comparables.
4. Implementar **una sola inserción de ECA** y, por separado, **una sola inserción de CA** en una ubicación controlada de YOLO11n-EF.
5. Medir métricas globales, por clase y según el tamaño de los objetos, con énfasis en fuego pequeño y humo.
6. Comparar la latencia de inferencia con lote de una imagen, memoria máxima, FPS, parámetros, FLOPs/MACs y tamaño de archivo.
7. Evaluar precisión reducida FP16 e INT8 en las variantes finalistas cuando la exportación y el dispositivo lo permitan.
8. Registrar limitaciones y condiciones necesarias para una implementación UAV **sin afirmar que se ha implementado o validado a bordo**.

---

## 3. Qué sabemos del artículo RGBT-3M y qué NO podemos asumir

**Fuente:** Zhang, Y.; Rui, X.; Song, W. (2025), DOI `10.3390/rs17152593`.

### Hechos reportados

- Se obtuvieron **17 862 pares** durante la recopilación; el conjunto **anotado para detección** consta de **11 220 pares RGB–térmicos** (= 22 440 imágenes individuales).
- El dataset anotado contiene **13 574 etiquetas de humo**, **11 315 de fuego** y **5 888 de persona**, total **30 777**.
- La distribución original es **7 854 pares para entrenamiento (70 %) y 3 366 para validación (30 %)**. **No** se describe un test externo independiente en esta partición.
- El artículo señala que las imágenes infrarrojas carecen de características evidentes del humo y que proporcionaron etiquetas térmicas **sin humo**.
- Los principales experimentos de fusión multimodal en el paper comparan **fuego y persona**, **no** las tres clases simultáneamente.
- Resultados publicados, **no reproducidos aún por este proyecto** (tabla 8, EF; tablas 7/11, modelo completo):

| Modelo del artículo | Precision | Recall | mAP50 | mAP50–95 | Alcance |
|---|---:|---:|---:|---:|---|
| YOLOv11-EF | 91.1 % | 89.8 % | 94.9 % | 58.2 % | Fuego y persona; arquitectura del artículo |
| CP-YOLOv11-MF | 92.5 % | 93.5 % | 96.3 % | 62.9 % | Fuego y persona; arquitectura del artículo |

**Advertencia de comparabilidad:** esos porcentajes **no son objetivos garantizados para YOLO11n**, ni pueden compararse directamente con nuestro mAP de **tres clases**, diferente partición o distinto protocolo.

### Condiciones propias de nuestra propuesta previa

- La copia descrita en `VM_Project_v1.pdf` contiene **11 220 pares** de resolución **640 × 480** y etiquetas `smoke`, `fire`, `person`.
- En una revisión inicial de **100 imágenes térmicas** se encontraron **tres canales idénticos**. Eso **NO prueba aún** que todos los archivos del dataset cumplan esta condición.
- El nombre de archivo incluye pistas de video (ej. `video10_frame_00096.jpg`). Verificar si permiten crear grupos realmente independientes.

### Implicaciones

1. **No implementar homografía ni M-RIFT**: se parte de imágenes ya alineadas; no inventar tareas de registro.
2. **No asumir que T es temperatura física**: puede ser una representación visual/gris de imagen térmica; auditar formato, rango y normalización.
3. **No mezclar sin revisar etiquetas térmicas y RGB**: hay una diferencia reportada respecto a humo. Definir una **fuente de verdad** de anotaciones por par, normalmente las etiquetas de referencia asociadas al RGB, verificando el registro.
4. **Evitar fuga temporal**: no mezclar fotogramas del mismo video en entrenamiento y prueba.
5. Si la copia no incluye secuencias originales, metadatos o suficientes videos, **documentar la limitación**; no inventar un test independiente.
6. El artículo evalúa modelos de capacidad diferente; **no asumir** que nuestra versión YOLO11n reproduce sus métricas.

---

## 4. Arquitectura experimental

### 4.1 EF base

```text
RGB (3 canales) ─────┐
                     ├─ Concat por canal ─ [B,4,H,W] ─ YOLO11n ─ detecciones
Térmica (1 canal) ───┘                                 ├─ smoke (humo)
                                                       ├─ fire (fuego)
                                                       └─ person (persona)
```

- Se utiliza **un solo Backbone**; no se implementa MF ni LF.
- Las dimensiones **de entrada al modelo** se verifican con una prueba sintética `[B, 4, H, W]`.
- Los pesos preentrenados de las capas compatibles deben conservarse. En la primera convolución de cuatro canales, documentar la inicialización del cuarto canal (p. ej., promedio de los filtros RGB o inicialización explícita). No afirmar que existe transferencia directa de un `3→4` sin adaptación.
- Mantener una lista fija de clases en todo el proyecto: `0: smoke`, `1: fire`, `2: person`, **solo si coincide con la fuente real; verificar primero**.
- Si el dataset tiene rangos distintos por modalidad, normalizar RGB y T correctamente, guardando la transformación para inferencia.

### 4.2 Variantes de atención

M3 y M4 insertan **un único** módulo en el **Neck**, después del C3k2 que genera P3. En el grafo verificado de YOLO11n, P3 es el nodo 16. La salida del módulo alimenta el nodo 17 hacia P4 y la entrada P3 de Detect en el nodo 23. A 640 × 640, ambos módulos conservan la forma `[B, 64, 80, 80]`. ECA añade 3 parámetros entrenables y Coordinate Attention añade 1.688. [Inserción en el grafo](src/models/yolo11n.py)

> **Importante para Codex:** P3 puede alimentar más de una ruta del grafo. La ubicación debe definirse por la **conectividad real de la versión concreta del modelo**, no por un índice de capa supuesto ni por un diagrama simplificado. Si una inserción altera la topología sin intención, **detenerse y reportar**.

**ECA — Efficient Channel Attention:**

```text
F [B,C,H,W]
    ↓ Global Average Pooling
[B,C,1,1]
    ↓ Conv1D local entre canales + Sigmoid
pesos [B,C,1,1]
    ↓ F * pesos (broadcast)
F' [B,C,H,W]
```

**Coordinate Attention (CA):** resume direcciones horizontal y vertical por separado; aprende pesos dependientes del canal y de coordenadas espaciales. Conservar `B,C,H,W` a la salida. **No confundir** sus siglas con el `Channel Attention (CA)` genérico de CPCA; en este documento `CA` = **Coordinate Attention**.

**Reglas de comparación:** mismo punto de inserción, una variante a la vez, mismos datos y entrenamiento. No instalar simultáneamente ECA+CA en los experimentos centrales. No modificar C2PSA original de YOLO11n sin establecer primero una referencia.

**¿Por qué no CPCA/PPAS?** CPCA incorpora atención por canales y espacial con más bloques; PPAS está pensado para fusión a nivel de características/ramas. Nuestro objetivo no es recrear CP-YOLOv11-MF sino **comprobar si mejoras mínimas compensan su costo en EF**. El paper mismo muestra que añadir PPAS en todas las etapas aumenta mucho la complejidad sin mejorar necesariamente mAP.

### 4.3 Atención no es poda

- ECA/CA asignan pesos a activaciones: un canal poco atendido **sigue existiendo**, consume memoria y participa en las convoluciones siguientes.
- **Poda estructurada** elimina físicamente canales y ajusta capas dependientes; es una ampliación, **no** un efecto automático de la atención.
- Un peso de atención promedio pequeño **no demuestra** que un canal sea inútil: puede ser crucial en casos raros de incendios pequeños.

---

## 5. Matriz de experimentos por prioridad

### P0 — **Obligatorios / camino crítico**

| ID | Trabajo | Red / entrada | Salida comprobable | Condición para avanzar |
|---|---|---|---|---|
| D0 | Auditoría completa | RGBT-3M | Reporte de pares, etiquetas, histograma, duplicados, canales y videos | No faltan parejas sin reportar; se entiende cómo se asignan clases |
| D1 | Protocolo de particiones | Por **video** cuando sea posible | `train/val/test` versionados con manifest; informe de fuga | Videos disjuntos; distribución de clases revisada |
| D2 | Pipeline RGB/T/EF | 3, 1 y 4 canales | Visualizaciones, tensores y test de carga | No se permutan canales, rangos ni cajas |
| M0 | Baseline RGB | YOLO11n-RGB | Checkpoint + métricas | Entrenamiento y validación completados |
| M1 | Baseline T | YOLO11n-T | Checkpoint + métricas | Etiquetas/protocolo consistentes |
| M2 | **Baseline principal EF** | **YOLO11n-EF de 4 canales** | Checkpoint + métricas | Métricas y latencia replicables |
| M3 | EF + **ECA** | 4 canales | Ablación sobre M2 | Igual protocolo que M2 |
| M4 | EF + **Coordinate Attention** | 4 canales | Ablación sobre M2 | Igual protocolo que M2 |
| V0 | Evaluación completa | M0–M4 | Precision, Recall, AP/mAP, tamaño de objeto y errores | Hay resultados por clase y tamaño |
| B0 | Benchmark comparable | M0–M4 | ms, FPS, MB pico, parámetros, FLOPs, tamaño | Misma máquina, entorno, resolución y batch=1 |

**Cinco entrenamientos principales:** M0, M1, M2, M3 y M4. Si el presupuesto de cómputo es bajo, priorizar **M0, M2 y M3**, y después M1/M4; no eliminar M2.

### P1 — **Importantes, tras obtener M2/M3/M4**

| ID | Prueba | Aplicar a | Regla |
|---|---|---|---|
| Q1 | FP16 | M2 y mejor variante con atención | Confirmar backend/hardware y evaluar nuevamente métricas |
| Q2 | INT8 | Solo si exportación/calibración viable | Calibrar con datos representativos **sin usar test**; comparar precisión |
| R1 | Resoluciones 512 vs 640 (u otras justificadas) | M2 y finalista | Mismo protocolo y conteo de objetos pequeños coherente |
| R2 | Degradación controlada RGB/térmica | M2 y finalista | Oscuridad, ruido, etc.; test independiente, sin modificar GT |
| S1 | ≥ 3 semillas en finalistas | M2 y finalista | Reportar media ± desviación; registrar costo |
| N1 | Falsas alarmas en negativos difíciles | Si hay datos negativos válidos | Reportar FP por imagen/secuencia, no solo Precision |

**No declarar universalmente que FP16 o INT8 son más rápidos**: depende de GPU, CPU, runtime y operadores compatibles. Registrar explícitamente el backend.

### P2 — **Opcionales / no bloquear entrega**

| ID | Extensión | Condición |
|---|---|---|
| X1 | EF con 6 canales | Control de redundancia térmica; no es contribución central |
| X2 | SimAM | Solo si hay presupuesto para una tercera ablation de atención |
| X3 | Poda estructurada 10 % / 20 % + fine-tuning | Solo si latencia/memoria justifican la complejidad; usar dependencias de grafo |
| X4 | Poda guiada por atención | Trabajo de investigación adicional; requiere controles por magnitud/BN y misma tasa efectiva de compresión |
| X5 | Segunda posición de ECA/CA | Tras elegir una variante y justificar el motivo |
| X6 | Dispositivo embarcado real | Solo si existe hardware disponible y protocolo reproducible |

---

## 6. Preparación del dataset y pruebas de integridad

### 6.1 Checklist D0

- [ ] Identificar **ruta real** del dataset y estructura de directorios; no asumir nombres inventados.
- [ ] Contar pares RGB/T, etiquetas y archivos sin correspondencia.
- [ ] Verificar resolución y formato (JPEG/PNG/TIFF), profundidad de bits, canales, rangos, valores NaN y archivos corruptos.
- [ ] Comprobar en **todos** los archivos térmicos si `T_R == T_G == T_B`; registrar porcentaje y excepciones.
- [ ] Comprobar coincidencia temporal/espacial de cada par por muestras visuales con cajas superpuestas.
- [ ] Revisar convenciones de cajas, etiquetas de humo y orden de clases.
- [ ] Examinar conteos por video y clases, secuencias repetidas y duplicados/near-duplicates.
- [ ] Reportar distribución de tamaño de cajas para `fire` y `smoke`.
- [ ] Guardar `dataset_audit.json` + tablas CSV + ejemplos visuales.

### 6.2 Particiones D1

La preparación vigente usa secuencias completas de RGBT-3M. Todas las variantes comparten los mismos pares y etiquetas.

| Partición | Videos | Pares RGB–T | Uso |
|---|---|---:|---|
| Entrenamiento | 3, 4, 5, 10 | 7 542 | Ajuste de pesos |
| Validación | 1 | 1 623 | Selección de modelos, épocas, hiperparámetros y umbrales |
| Test de desarrollo | 2, 8 | 1 295 | Evaluar las variantes con la configuración fijada |
| Prueba final reservada | 9 | 760 | Evaluar por separado sobre los MP4 originales |

- Los videos 6 y 7 se conservan como MP4 originales. Carecen de pares y etiquetas en el dataset procesado.
- El video 9 queda excluido de las tres particiones de desarrollo y de cualquier decisión de entrenamiento, selección, calibración o ajuste. Para la prueba final se usará la configuración fijada, incluidos los umbrales y, si se usan, el seguimiento y las alertas.
- [configs/split_by_video.json](configs/split_by_video.json) fija la asignación de videos. En `artifacts/prepared_by_video/`, `pairs.json` alimenta al cargador, `train.csv`, `val.csv` y `test.csv` registran la misma asignación y `preparation.json` guarda los conteos y la huella. La asignación es explícita. La semilla 42 se reserva para los experimentos.
- Las tres clases están representadas en cada partición de desarrollo. La validación cubre una secuencia, así que sus métricas deben interpretarse con ese alcance.
- El split **70/30 del paper es entrenamiento/validación**. La copia original de la propuesta llamaba al 30 % «prueba»: no reproducir ese nombre sin ajustar el protocolo.
- El **test queda congelado**: no usarlo para elegir arquitectura, umbrales, épocas, aumentos ni cuantización.

### 6.3 Pipeline multimodal D2

- Formar `Concat(R,G,B,T)` **antes del Backbone**. No mezclar T en la conversión HSV ni aplicar transformaciones RGB de color a T.
- Redimensionamiento, crop, flip y transformaciones geométricas deben aplicarse **de forma idéntica** a ambas modalidades y cajas.
- Documentar interpolación para T y rangos de intensidad; no asumir que térmica equivale a temperatura calibrada.
- Guardar imágenes/etiquetas procesadas de forma reproducible o generarlas en un DataLoader determinista.
- Probar `torch.Size([2,4,640,640])` y detecciones de tres clases sin errores antes de entrenar.
- Verificar `shape`, `dtype`, `device`, normalización, orden RGB/BGR y que se preserven los canales al exportar.

---

## 7. Entrenamiento y reproducibilidad

**Configuración inicial PROPUESTA, no fijada sin comprobar recursos:**

| Configuración | Propuesta |
|---|---|
| Base | YOLO11n, pesos preentrenados compatibles |
| Resolución | 640 × 640 inicialmente |
| Clases | Tres: `smoke`, `fire`, `person` (verificar IDs originales) |
| Optimizador | SGD como referencia comparable |
| Momentum | 0.937 |
| Weight decay | 0.0005 |
| Épocas | Hasta 150 con parada temprana (decisión preliminar) |
| Batch | El que permita GPU/memoria, registrado y consistente entre variantes |
| Semilla inicial | 42 |
| Semillas finalistas | 42, 123, 2026 como ejemplo; fijarlas **antes** de comparar |
| Data augmentation | La misma para todos, compatible con ambas modalidades |

- El paper de RGBT-3M reporta otro protocolo (200 épocas, batch 4, SGD, etc.). **Nuestro protocolo debe quedar explícito**; si hacemos una réplica del original, sería otro experimento.
- Conservar pesos, `requirements.lock` o versiones, hiperparámetros YAML/JSON, commit de código, split, semilla y logs de cada ejecución.
- Para `YOLO11n-T`, comprobar cómo se adapta el preentrenamiento a una entrada monocanal; documentar la política de inicialización.
- Guardar checkpoints `best` y `last`; no usar el test para seleccionar `best`.
- Si se usa entrenamiento mixto AMP, documentarlo y aplicarlo de forma coherente; **AMP de entrenamiento ≠ exportación FP16 para inferencia**.
- Para ECA/CA: comprobar gradientes, shape y exportabilidad del operador antes de gastar horas entrenando.

---

## 8. Métricas, benchmark y criterios de decisión

### 8.1 Calidad del detector

- **Globales:** Precision, Recall, mAP50, mAP50–95, F1 (cuando se defina un umbral), curvas P–R y matriz de confusión.
- **Por clase:** Precision, Recall, AP50 y AP50–95 de **fuego, humo, persona**.
- **Tamaño de objeto:** AP/recall para fuego pequeño, mediano y grande. Si se usan umbrales COCO, documentar su aplicación tras el resize y **el número de ejemplos** en cada grupo; no presentar AP pequeño si carece de soporte estadístico.
- **Errores críticos:** falsos negativos de fuego/humo, falsas alarmas en escenas sin fuego/humo, confusión fuego/humo/persona.
- **Inferencia multimodal:** reportar resultados por clase aunque el mAP global cambie poco; la T puede beneficiar fuego y no beneficiar humo.
- Usar exactamente el mismo conjunto de prueba y configuración de evaluación para todos los modelos.

### 8.2 Eficiencia

- **Parámetros**, **FLOPs o MACs** (especificar cuál: no son sinónimos), tamaño del archivo (MB).
- **Memoria pico** CPU RAM y/o GPU VRAM (indicar método e incluir buffers si se miden).
- **Latencia media, mediana y p95** en ms/imagen; **FPS** derivado del tiempo correspondiente.
- Medir por separado `preprocesamiento`, `inferencia de red` y `postprocesamiento`:

  `T_total = T_pre + T_red + T_post`

- **Batch=1**, misma resolución, mismo dispositivo, mismo runtime, modo inferencia (`eval`, `no_grad`/`inference_mode`), warm-up y sincronización correcta de GPU.
- Protocolo sugerido: 100 inferencias de calentamiento + 500 mediciones (ajustar y registrar). Medir con imágenes representativas, no solo un tensor aleatorio para el reporte final.
- No comparar velocidades entre motores diferentes (PyTorch vs TensorRT, FP32 vs FP16) sin identificarlo en la tabla.
- Consumo energético o vatios: **solo** si existe instrumento/telemetría fiable; no estimar por FLOPs.
- Si se mide exclusivamente en un PC, **no declarar tiempo real en UAV**.

### 8.3 Regla de selección — **decidir antes de ver el test**

**Criterios de diseño iniciales, sujetos a revisión antes de los experimentos:**

1. No empeorar claramente **recall de fuego** y **recall de humo**.
2. Priorizar mejoras en **fuego pequeño** si hay suficientes ejemplos.
3. Observar mAP50–95 por clase y global.
4. Preferir incrementos de latencia pequeños (objetivo exploratorio: atención <10 % de latencia adicional).
5. Elegir una variante situada en la **frontera de Pareto** calidad–latencia–memoria, no necesariamente la de mayor mAP.
6. Si ECA y CA no justifican su costo, **el ganador puede ser EF original**.

No usar la palabra **«supera»** si las diferencias son mínimas, variables entre semillas o no se evalúan en un test independiente.

---

## 9. Implementación: organización sugerida del repositorio

> Estructura **propuesta**; adaptar a los archivos reales si ya existe un repositorio. No mover ni borrar código existente sin revisar.

```text
repo/
├── AGENTS.md                   # Instrucciones breves para Codex
├── PROJECT_CONTEXT.md          # Este documento: fuente de decisiones
├── README.md                   # Instalación, uso, estructura y resultados
├── pyproject.toml o requirements.txt
├── configs/
│   ├── dataset.yaml            # Dataset, clases, rutas
│   ├── base.yaml               # Entrenamiento/semillas
│   ├── yolo11n_ef.yaml         # Arquitectura EF 4ch si hace falta
│   ├── yolo11n_ef_eca.yaml     # Variante ECA
│   └── yolo11n_ef_ca.yaml      # Variante Coordinate Attention
├── src/
│   ├── data/                    # Auditoría, splits, carga y transforms RGB-T
│   ├── models/                  # ECA, CA, creación de YOLO11n-4ch
│   ├── train.py                 # Entrenamiento con config reproducible
│   ├── evaluate.py              # Resultados generales / por clase / tamaño
│   ├── benchmark.py             # Latencia y memoria con backend especificado
│   └── export.py                # Exportación si el backend lo permite
├── scripts/
│   ├── audit_dataset.py
│   ├── build_splits.py
│   └── smoke_test.py
├── tests/
│   ├── test_rgbt_pairs.py
│   ├── test_four_channel_loader.py
│   ├── test_geometric_sync.py
│   ├── test_attention_shapes.py
│   ├── test_model_forward.py
│   └── test_split_leakage.py
├── experiments/
│   ├── registry.csv            # ID, config, split, commit, seed, checkpoint
│   └── results_summary.csv     # Métricas reales; inicialmente vacío
├── reports/                     # Figuras, tablas, análisis, manifest
├── data/                        # Dataset local; NO subir imágenes al repo
└── runs/                        # Pesos/logs generados; no versionar binarios grandes
```

### Contratos mínimos del código

- `audit_dataset`: no modificar datos originales; producir informe y ejemplos de errores.
- `build_splits`: generar `train.csv`, `val.csv`, `test.csv` con ID de video; comprobar intersección vacía entre grupos.
- `data loader`: devolver tensor `B×C×H×W` con `C=3`, `C=1` o `C=4` y cajas/clases consistentes.
- `model factory`: crear M0–M4 por config; **no duplicar arquitecturas manualmente**; validar `forward` antes de entrenar.
- `attention ECA/CA`: preservar `B,C,H,W`; contar parámetros agregados y verificar gradiente.
- `train`: escribir metadata de reproducibilidad automáticamente.
- `evaluate`: exportar un archivo por modelo con las métricas y soportes por clase/tamaño.
- `benchmark`: guardar backend, dispositivo, dtype, lote, resolución, warmup, iteraciones y resultados.
- `export`: ejecutar primero prueba de salida numérica contra PyTorch y después benchmark; no asumir compatibilidad de CA/ECA.

### Aceptación mínima por módulo

```text
[ ] D0 identifica errores/ausencias y reporta conteos reproducibles.
[ ] D1 impide fuga por video o documenta limitación verificable.
[ ] D2 conserva 4 canales, cajas y geometría sincronizada.
[ ] M2 hace forward/entrena/valida con 3 clases sin errores.
[ ] ECA/CA mantienen dimensiones y no alteran indebidamente el Neck.
[ ] V0 produce resultados por clase y tamaño sin completar celdas inventadas.
[ ] B0 reporta latencia/memoria y el hardware usado.
[ ] La comparación final contiene la configuración exacta de cada modelo.
```

---

## 10. Instrucciones explícitas para Codex: orden de trabajo

**No comenzar por implementar ECA/CA.** Primero se requiere una base reproducible.

1. **Inspeccionar el repositorio y dataset existentes**. Crear inventario; no sobreescribir código o datos.
2. **Fase D0:** implementar auditoría y generar `reports/dataset_audit.md` + JSON/CSV. Consultar o documentar cualquier ambigüedad de etiquetas.
3. **Fase D1:** construir manifiestos de train/val/test por video y comprobar la ausencia de fuga.
4. **Fase D2:** construir pruebas de carga multicanal, visualización y `smoke_test.py` de tensores.
5. **M0/M1/M2:** preparar configuraciones y ejecutar primero **un paso de entrenamiento de prueba**; los entrenamientos extensos solo cuando estén comprobados recursos/argumentos y exista autorización del usuario.
6. **M3:** crear módulo ECA, registrar su posición exacta en el grafo YOLO11n, probar salida, gradientes y exportabilidad.
7. **M4:** repetir con Coordinate Attention, manteniendo la misma posición.
8. **V0/B0:** implementar reportes y benchmark que funcionen antes de comparar resultados finales.
9. **Q1/Q2:** solo entonces probar FP16 e INT8; reportar incompatibilidades de backend sin ocultarlas.
10. **P2:** poda, SimAM y otros módulos **únicamente** si se solicitan expresamente o se termina primero el núcleo del trabajo.

### Reglas de ingeniería

- No modificar ni borrar los PDFs originales, etiquetas originales o imágenes originales.
- No descargar datasets pesados ni entrenar durante horas sin que el usuario lo pida explícitamente; entregar scripts/configs primero.
- No cambiar `ultralytics`, PyTorch o CUDA globalmente sin inspeccionar primero el entorno; usar un entorno aislado y versiones registradas.
- No asumir que todas las versiones de Ultralytics aceptan cualquier número de canales o exportan módulos custom: probarlo en la instalación concreta.
- No presentar resultados del paper como propios ni rellenar tablas con valores hipotéticos.
- Preservar la trazabilidad: cada corrida debe conservar `config`, `commit`, `seed`, `split`, `hardware` y `software versions`.
- Priorizar soluciones simples, fáciles de reproducir, compatibles con una aplicación posterior en UAV y que no aumenten innecesariamente la latencia.
- Si se encuentra un problema científico o de datos que invalida un experimento, **reportarlo y detener ese experimento**, no arreglarlo silenciosamente.
- Documentar cada modificación arquitectónica indicando **nodo de origen, conexiones entrantes y salientes, shape, número de parámetros y justificación**.

---

## 11. Entregables y tabla maestra de resultados

### Entregables mínimos

1. Auditoría y manifiesto del dataset, política de anotaciones y split reproducible.
2. Modelos M0–M4 y sus archivos de configuración/checkpoints.
3. Comparación de **las tres clases**, con prioridad de fuego/humo y fuego pequeño.
4. Benchmark de parámetros, operaciones, memoria y latencia.
5. Gráficas Precision–Recall, ejemplos de detecciones/falsos positivos/falsos negativos y análisis de Pareto.
6. Modelos FP16/INT8 solo cuando sean compatibles y evaluados.
7. Documento final de resultados, limitaciones, referencias y conclusiones honestas.

### Tabla maestra — completar **solo tras ejecutar**

| Modelo | mAP50 | mAP50–95 | Recall fuego | Recall humo | AP fuego pequeño | Parámetros | GFLOPs / GMACs | Latencia ms (batch=1) | Memoria pico MB |
|---|---|---|---|---|---|---|---|---|---|
| M0 YOLO11n-RGB | — | — | — | — | — | — | — | — | — |
| M1 YOLO11n-T | — | — | — | — | — | — | — | — | — |
| **M2 YOLO11n-EF (4ch)** | — | — | — | — | — | — | — | — | — |
| M3 YOLO11n-EF + ECA | — | — | — | — | — | — | — | — | — |
| M4 YOLO11n-EF + CA | — | — | — | — | — | — | — | — | — |
| M2 FP16 | — | — | — | — | — | — | — | — | — |
| Mejor atención FP16 | — | — | — | — | — | — | — | — | — |
| Finalista INT8 | — | — | — | — | — | — | — | — | — |

### Decisión de alcance

**Camino crítico:** D0 → D1 → D2 → M0/M1/M2 → M3/M4 → V0/B0.\
**Optimización prioritaria:** Q1, después Q2 si corresponde.\
**Fuera del camino crítico:** Poda, SimAM, EF de 6 canales, M-RIFT y hardware UAV real.

---

## 12. Bibliografía priorizada

### Fundamentales (leer primero)

1. **Zhang, Y.; Rui, X.; Song, W. (2025).** “A UAV-Based Multi-Scenario RGB-Thermal Dataset and Fusion Model for Enhanced Forest Fire Detection.” *Remote Sensing*, 17(15), 2593. DOI: [10.3390/rs17152593](https://doi.org/10.3390/rs17152593). **Base de datos, método y comparación EF/MF/LF.**
2. **Wang, Q. et al. (2020).** “ECA-Net: Efficient Channel Attention for Deep Convolutional Neural Networks.” *CVPR*. [Artículo oficial](https://openaccess.thecvf.com/content_CVPR_2020/html/Wang_ECA-Net_Efficient_Channel_Attention_for_Deep_Convolutional_Neural_Networks_CVPR_2020_paper.html). **Implementación de ECA.**
3. **Hou, Q.; Zhou, D.; Feng, J. (2021).** “Coordinate Attention for Efficient Mobile Network Design.” *CVPR*. [Artículo oficial](https://openaccess.thecvf.com/content/CVPR2021/html/Hou_Coordinate_Attention_for_Efficient_Mobile_Network_Design_CVPR_2021_paper.html). **Implementación de CA.**
4. **Ultralytics, documentación técnica de YOLO11**. [YOLO11](https://docs.ultralytics.com/models/yolo11/), [multiespectral](https://docs.ultralytics.com/datasets/detect/coco8-multispectral/), [exportación](https://docs.ultralytics.com/modes/export/). **APIs, formatos y compatibilidad; versionar la dependencia.**

### Antecedentes cercanos a eficiencia RGB–térmica (para contextualizar novedad)

5. **Wu, J. et al. (2026).** “RTA-FireNet: a lightweight RGB-thermal asymmetric detector for early forest fire detection from UAV imagery.” *Geomatics, Natural Hazards and Risk*. DOI: [10.1080/19475705.2026.2698968](https://doi.org/10.1080/19475705.2026.2698968). **Antecedente ligero sobre YOLO11; revisar protocolo antes de comparar cifras.**
6. **“A Lightweight Asymmetric RGB–Thermal Multi-Scale Detection Network for UAV Forest Fire Monitoring” (2026).** *Electronics*, 15(19), 4554. [Artículo — YOLO-ATF](https://www.mdpi.com/2079-9292/15/19/4554). **Otro método multimodal ligero; cotejar clases, datasets y hardware.**
7. **“FireRGBTNet: A Lightweight Forest Fire Detection Model Based on Efficient RGB–Thermal Fusion” (2026).** *Forests*, 17(8), 955. [Artículo](https://www.mdpi.com/1999-4907/17/8/955). **Fusión multimodal y eficiencia; no asumir comparación directa.**

### Complementarias / extensiones

8. **Yang, L. et al. (2021).** “SimAM: A Simple, Parameter-Free Attention Module for Convolutional Neural Networks.” *ICML*. [Artículo](https://proceedings.mlr.press/v139/yang21o.html). **Tercera atención opcional.**
9. **Liu, Z. et al. (2017).** “Learning Efficient Convolutional Networks through Network Slimming.” *ICCV*. [Artículo](https://openaccess.thecvf.com/content_iccv_2017/html/Liu_Learning_Efficient_Convolutional_ICCV_2017_paper.html). **Fundamento de poda.**
10. **Fang, G. et al. (2023).** “DepGraph: Towards Any Structural Pruning.” *CVPR*. [Artículo](https://openaccess.thecvf.com/content/CVPR2023/html/Fang_DepGraph_Towards_Any_Structural_Pruning_CVPR_2023_paper.html). **Dependencias durante poda estructurada.**

### Referencias de la propuesta original que conviene conservar según pertinencia

11. **Chen, X. et al. (2022).** “Wildland Fire Detection and Monitoring Using a Drone-Collected RGB/IR Image Dataset.” *IEEE Access*, 10, 121301–121317. **Antecedente de datos RGB/IR.**
12. **Rui, X. et al. (2023).** “A RGB-Thermal based adaptive modality learning network for day–night wildfire identification.” *International Journal of Applied Earth Observation and Geoinformation*, 125, 103554. **Fusión día/noche.**
13. **Kularatne, S. D. M. W. et al. (2024).** “FireMan-UAV-RGBT: A Novel UAV-Based RGB-Thermal Video Dataset for the Detection of Wildfires in the Finnish Forests.” *IEEE ETFA*. **Otros escenarios para una futura generalización.**
14. **Özer, S.; Ndigande, A. P. (2024).** “VisIRNet: Deep Image Alignment for UAV-taken Visible and Infrared Image Pairs.” [arXiv:2402.09635](https://arxiv.org/abs/2402.09635). **Solo contexto futuro: el alineamiento NO forma parte de esta implementación.**

### Precaución al redactar el estado del arte

- EF, ECA, CA, cuantización y poda **son técnicas existentes**. El aporte propuesto es la **comparación controlada** para YOLO11n + RGBT-3M + tres clases + eficiencia.
- Evitar afirmar originalidad absoluta, superioridad general o desempeño en UAV real.
- Comparar resultados publicados solo cuando **clases, splits, IoU, tamaño de entrada y hardware** sean equiparables.

---

## 13. Próxima tarea concreta

**Primer cambio a implementar con Codex:** crear una auditoría reproducible del dataset, sin modificar los datos originales, que identifique pares RGB/T, clases y etiquetas, compruebe la duplicación de canales térmicos y agrupe las imágenes por video. Entregar un reporte con problemas encontrados y un plan de splits independientes.

**No comenzar todavía con el entrenamiento completo ni con módulos de atención.** Una vez completado D0/D1/D2, ejecutar un `smoke test` de YOLO11n-EF de cuatro canales; posteriormente entrenar M2 y usarlo como referencia para M3/M4.

## 14. Fase vigente de transferencia multidataset

Esta fase mide el aporte del preentrenamiento antes de comparar nuevos
mecanismos de atención. Los códigos P0–P5 de esta fase son estrategias de
inicialización y ajuste. M0–M4 conservan sus arquitecturas, y las tablas,
configuraciones y corridas de las secciones anteriores siguen siendo
referencias históricas.

La partición nueva usa los videos 2, 3, 4, 5, 8 y 10 (8.837 pares) para
entrenar y el video 1 (1.623 pares) para seleccionar modelos. El video 9
(760 pares) queda reservado para la evaluación final. Las comparaciones
P0–P5 deben compartir dataset, pesos COCO de origen, dispositivo,
hiperparámetros y aumentos en el ajuste final. Registrar las diferencias de
presupuesto entre las fases auxiliares.

### Preparación y procedencia

- D-Fire aporta RGB para humo y fuego. Se usan ambas carpetas publicadas
  para preentrenamiento, puesto que la fase no usa su reparto publicado
  como evaluación independiente. Los negativos de fuego y humo anotados
  se conservan durante la etapa de dos clases.
- FLAME2-DT conserva por caja si proviene de RGB o IR. El canal térmico
  se lee del PNG monocromático obtenido con la LUT inversa Rainbow 1.
  La etapa utiliza la unión de anotaciones y queda sujeta a las
  limitaciones de alineamiento y semántica detectadas en la auditoría.
- IGNITE usa `ignite_candidate_v1`, con 1.295 pares y 24.816 cajas
  candidatas antes de separar la sonda de cuatro imágenes. La ventana fija
  de 10–190 °C genera el cuarto canal. El clasificador de focos calientes
  se reinicializa al pasar a humo, fuego y persona. Las máscaras vacías
  quedan fuera.
- Las sondas de las etapas auxiliares comprueban el validador y no sirven
  para elegir el checkpoint. Se transfiere el último EMA de cada etapa.
  Para el ajuste final se conserva y evalúa `best.pt` en el video 1.

El punto de entrada es `experiments.train_transfer`. El README contiene
los comandos de preparación, prueba, entrenamiento, reanudación,
comparación y benchmark. Los resultados obtenidos durante las pruebas
cortas comprueban infraestructura. Su muestra reducida queda fuera de las
comparaciones experimentales.

## 15. Piloto de homogeneización multidominio

La preparación de RGBT_Unified_v1 estudia si un criterio común y más diversidad de escenas ayudan a la detección de humo, fuego y personas. Mantiene M0–M7 y P0–P5 como referencias reproducibles. El [informe del piloto](reports/dataset_harmonization/README.md) reúne 120 muestras de cada fuente auxiliar y 48 pares de referencia de los videos 2, 3, 4, 5, 8 y 10. Ninguna anotación de este piloto utiliza los videos 1 o 9. Se conserva el video 1 como validación fija para el futuro entrenamiento y el video 9 como evidencia exploratoria archivada.

FLAME2-DT e IGNITE aportan pares RGB–T potenciales para entrenamiento. D-Fire conserva una salida RGB de tres canales. Antes de ampliar el piloto, completar la revisión ciega, verificar la exhaustividad de las tres clases y adjudicar casos ambiguos. Los experimentos futuros P6–P8 y la cohorte de control se detallan en el informe.

La [prueba de automatización](reports/dataset_harmonization_automation/README.md) compara propuestas externas de fuego, humo y persona sobre las 360 muestras auxiliares, junto con morfología y propagación temporal. El visor permite separar la referencia ciega y aprobar trayectorias sin declarar una imagen exhaustivamente verificada. Los resultados del piloto permiten ordenar el trabajo de revisión. La ampliación masiva depende de medir precisión, omisiones y tiempo sobre una muestra revisada.

## 16. Infraestructura experimental multidominio

Las nuevas entradas `experiments.multidomain`, `experiments.grouped_validation`,
`experiments.optuna_multidomain`, `experiments.experimental_probe` y
`experiments.experimental_audit` preparan los ensayos P6–P8 y su control.
Incluyen aumentos RGB–T, muestreo con presupuesto de actualizaciones,
supervisión parcial aislada, dos variantes M5 con P2, auditoría de errores
y métricas de falsas alarmas. El
[informe de infraestructura](reports/experimental_infrastructure/README.md)
documenta hipótesis, comandos, sondas y el benchmark en GTX 1650.

Los folds toman los videos 2, 3, 4, 5, 8 y 10, agrupables por incendio
cuando se verifique su procedencia. El video 1 queda como validación
histórica, el 9 como evaluación exploratoria archivada y FireMan-UAV-RGBT
como fuente externa reservada. Las pruebas cortas verifican el flujo de
datos y entrenamiento. La comparación del efecto de homogeneizar etiquetas
depende de cohortes aprobadas con exactamente los mismos pares y reparto.
Los videos 6 y 7 requieren confirmar negativos por clase y validar pares
sincronizados antes de medir falsas alarmas.

## 17. Auditoría semiautomática RGB–T

El comando `scripts.audit_rgbt_data` genera una cola de revisión por video,
candidatos térmicos sin asignación automática de clase y mediciones de
sincronía y registro. Una transformación solo se autoriza al confirmar el
pareo temporal y comprobar puntos espaciales independientes. La variante
factorial A–D aplica correcciones exclusivamente a entrenamiento y mantiene
la misma validación. El
[informe de auditoría](reports/rgbt_data_audit/README.md) recoge el piloto,
los comandos y las limitaciones.
