# Piloto de auditoría semiautomática RGB–T

El piloto usa 26 pares de cada video de entrenamiento de RGBT-3M y retiene 20 por video. Selecciona un fotograma por bloque temporal según el desacuerdo espacial, las regiones térmicas candidatas y la evidencia RGB. FLAME2-DT aporta cuatro fotogramas por secuencia con partición original `train`. IGNITE aporta cuatro por secuencia aprobada. La validación de RGBT-3M, el video 9 y FireMan-UAV-RGBT quedan fuera de los cálculos. El tamaño de este piloto permite comprobar el procedimiento y acotar el trabajo humano.

## Resultados y criterios de aceptación

| Fuente | Pares auditados | Cola de revisión | Propuestas térmicas prioritarias en la cola |
| --- | ---: | ---: | ---: |
| RGBT-3M | 156 | 120 | 720 |
| FLAME2-DT | 20 | 20 | 120 |
| IGNITE | 16 | 16 | 82 |

El piloto registró **93,51 s en CPU**, incluidos **56,41 s** de apoyo de detectores RGB y una mediana de **56 ms por par** para registro y auditoría de etiquetas. El detector R3-E6 alcanzó **1.261 MiB** de memoria residente del proceso. En RGBT-3M la mediana de información mutua pasó de 0,136 a 0,150 en los candidatos y la de concordancia de bordes de 0,143 a 0,161. Son métricas medidas sobre los pares ajustados. La evidencia independiente determina la validez geométrica. [Resumen medido](pilot_summary.json) · [Video 4 antes y después](../../artifacts/rgbt_data_audit_development/visuals/rgbt3m_video4.jpg)

La sonda temporal encontró 24 trayectorias en 10 intervalos, con IoU mediana de retorno 0,962 y de destino 0,826 frente a etiquetas originales. El resultado es una comprobación técnica, con sesgo hacia intervalos con etiquetas en ambos extremos. El flujo con extremos humanos y el materializador A–D también se comprobaron con fixtures; su rendimiento sobre revisiones reales sigue pendiente.

**Sincronización.** Se leen tres ventanas de siete segundos de cada par de MP4. Se compara el movimiento de cámara en las dos modalidades mediante correlación de fase intramodal, por tiempo y frecuencia nativa. La búsqueda de desfase se mide a pasos aproximados de 0,2 s y requiere picos consistentes en las tres ventanas. Los seis videos quedaron inconcluyentes en el piloto. Este muestreo sirve para proponer ventanas de revisión. La corrección exige observaciones temporales independientes y permite un desajuste de hasta 50 ms para usar el par existente. Si se confirma un retardo superior, primero hay que volver a emparejar desde los MP4. En FLAME2-DT e IGNITE se conserva el pareo entregado y se exige evidencia temporal independiente antes de autorizar un cambio espacial.

**Registro.** Se ajusta una similitud IR→RGB por fotograma con información mutua, concordancia de bordes y autosemejanza local. La búsqueda se realiza a 160 × 120 y la matriz se lleva a la resolución original. Se guarda cada estimación, la ganancia antes/después, el desacuerdo entre métodos y el rango P90–P10 de desplazamiento, rotación y escala. En RGBT-3M el video 2 dio estimaciones relativamente estables y los otros cinco alcanzaron alguna condición de variabilidad o ambigüedad. El video 4 mostró el mayor rango horizontal del piloto de RGBT-3M. El resultado también puede reflejar ambigüedad de la métrica entre modalidades. **Cero transformaciones autorizadas.** Para aceptar una se necesitan al menos cuatro correspondencias RGB–IR independientes, cobertura espacial mínima de 6 %, mejora clara y error mediano ≤4 px, error máximo ≤10 px y acuerdo suficiente entre métodos. Se aplican únicamente al par validado.

**Anotaciones.** El código compara contraste local, percentiles y componentes con cierre 3 × 3. IGNITE incorpora primero componentes del TIFF ≥80 °C. RGBT-3M inspecciona extremos claros y oscuros como evidencia relativa. Se conservan las cajas de origen y se registran posibles duplicados, regiones sin caja, IoU, diferencia de centro y razón de área. El piloto usa R3-E6 en RGB para RGBT-3M y la inferencia local previa como complemento en las fuentes auxiliares. Por imagen se muestran hasta seis propuestas prioritarias y se puede consultar la capa completa. Los conteos geométricos usan la rejilla nominal si falta registro y requieren adjudicación. Las comparaciones de área y los píxeles calientes no prueban combustión. Mantener como indeterminada una región sin proyección confiable deja fuego como desconocido o solo positivos confirmados. Una región con proyección autorizada puede excluirse localmente de la pérdida negativa.

**Temporal.** Se reutiliza Lucas–Kanade con control de escena, consistencia ida/vuelta, escala, apariencia y corroboración en el extremo. Las cuentas de aparición, desaparición, división y unión son hipótesis de asociación. El piloto contra etiquetas originales es una prueba técnica y conserva por separado los extremos verificados. El comando `track` exige dos fotogramas con revisión humana y genera una carpeta de revisión con el segmento y la aprobación conjunta existente. El acceso a RGB sin procesar del MP4 requiere un desplazamiento de índice conocido y confirma la coincidencia de ambos extremos por imagen. Los paquetes de seguimiento frenan la propagación al perder identidad, cambiar de escena o exceder ocho saltos. SAM 2.1 Tiny queda como comparación opcional con pesos locales y estado de video en CPU. El piloto disponible se ejecutó con flujo óptico. Aún falta medir la alternativa SAM 2 en la GTX 1650 y la calidad contra referencias humanas.

## Ejecución

```bash
python -m scripts.audit_rgbt_data pilot --rgb-detector --output artifacts/rgbt_data_audit_repeat
python -m scripts.serve_harmonization --port 8766 --directory artifacts/harmonization_auto_v2 \
  --audit-directory artifacts/rgbt_data_audit_development
```

La misma URL incorpora las opciones **Auditoría** en el selector de origen. Filtra la secuencia, abre **Ver propuestas térmicas** y selecciona las regiones que requieren decisión. Los borradores anteriores quedan en su piloto original y se pueden consultar desde la cola cuando coincida el fotograma. El JSON se exporta por piloto. El comando del servidor se usa cuando el puerto 8766 está libre.

La salida del piloto incluye `sync.json`, `audit.json`, `queue.csv`, `temporal_proxy.json` y figuras en `visuals/`. En las figuras se distingue el candidato del registro autorizado.

Para validar registro, pasa `--anchors` con un JSON que vincule tres hitos temporales revisados por secuencia y al menos cuatro pares espaciales independientes por ID. Cada par espacial es `[[x_rgb,y_rgb],[x_ir,y_ir]]` normalizado en [0,1] y marcado sobre elementos estáticos reconocibles en ambas imágenes. Las observaciones temporales son `[segundo_rgb,segundo_ir]`. El candidato se elige antes de evaluar esos puntos. Este ejemplo mínimo muestra el esquema.

```json
{
  "temporal":{"video4":{"reviewer":"revisor","independent_landmarks_seconds":[[5,5],[12,12.01],[30,30.01]]}},
  "spatial":{"rgbt3m__video4_frame_02972":[[[0.2,0.2],[0.18,0.19]],[[0.8,0.2],[0.78,0.19]],[[0.2,0.8],[0.18,0.79]],[[0.8,0.8],[0.78,0.79]]]}
}
```

Si los fotogramas de la cola están muy separados, `clip --pilot … --review … --left ID --horizon 4 --output …` prepara los vecinos consecutivos de un RGBT-3M ya verificado. La carpeta contiene `reviews.seed.json` con el borrador verificado del extremo inicial. Importa ese archivo en su visor y revisa el último fotograma de forma independiente.

Para probar un intervalo revisado, usa `track --pilot … --review … --left ID --right ID --output …`. La opción `--raw-offset N` usa el MP4 RGB de RGBT-3M. Las opciones `--sam2 /ruta/sam2.1_hiera_tiny.pt --device 0` agregan la comparación opcional en el entorno donde esté instalado SAM 2. Para aprobar el segmento, abre el piloto que crea `track` y comprueba cada imagen de la tira antes de aprobar la trayectoria.

## Diseño factorial A–D

| Variante | Térmica RGB–T | Etiquetas |
| --- | --- | --- |
| A | Original | Originales |
| B | Derivada en pares que pasan los controles | Originales |
| C | Original | Corregidas tras revisión |
| D | Derivada en los mismos pares de B | Las mismas de C |

```bash
PILOTO=artifacts/rgbt_data_audit_development
python -m scripts.audit_rgbt_data variants --pilot "$PILOTO/pilot.json" \
  --audit "$PILOTO/audit.json" --output artifacts/rgbt_data_factorial_v1 --plan
```

Cuando haya correcciones elegibles, pasa `--review` con el JSON exportado y quita `--plan`. El materializador está acotado al experimento de RGBT-3M, que dispone de etiquetas originales de las tres clases. Las auditorías de FLAME2-DT e IGNITE apoyan la revisión auxiliar. El materializador conserva los mismos IDs, RGB, clases, validación y asignación a particiones. B y D comparten PNG derivados. C y D comparten TXT nuevos. Se registran los hashes y la matriz aplicada. Las cuatro vistas comparten un manifiesto de supervisión parcial. Las propuestas prioritarias pendientes dejan fuego como desconocido si falta registro o generan una región de exclusión si hay proyección validada. Los positivos confiables se mantienen. Usa `experiments.multidomain partial` y fija arquitectura, inicialización, semilla, resolución, muestreo, épocas y pasos. El materializador se detiene si todavía no hay correcciones elegibles. El piloto no inició entrenamiento.

[Registro por información mutua](https://pubmed.ncbi.nlm.nih.gov/9101328/) · [API de video de SAM 2](https://github.com/facebookresearch/sam2)

### Ajuste manual en el visor

Para un par de entrenamiento de FLAME2-DT, elige **Puntos manuales** y pulsa **Marcar puntos**. Haz clic primero en una referencia fija del RGB y luego en la misma referencia de la térmica original. Marca al menos cuatro pares repartidos por la escena. Con más de cuatro se usa RANSAC. **Quitar último punto** y **Borrar puntos** permiten corregir la selección. **Calcular y mostrar ajuste** carga la superposición sobre RGB. **Aplicar ajuste a la revisión** guarda la matriz y los puntos en el borrador y proyecta las cajas IR. Los originales se conservan.
