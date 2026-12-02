# Reportes

Esta carpeta reúne las comparaciones entre modelos y el informe final del video 9. Los registros de cada corrida se guardan en `runs/<variante>/<corrida>/`.

`python -m src.evaluate` genera los CSV de comparación global y por clase con
los resultados de validación guardados en las corridas completas.

`python -m src.plot_curves` genera las curvas de pérdidas y métricas en
`reports/curvas/` a partir del último `results.csv` de cada modelo. También acepta
rutas a CSV específicos como argumentos. Una corrida interrumpida aparece hasta
la última época registrada.
Si hay un `train_metrics.csv`, la gráfica de métricas también muestra las
mediciones de entrenamiento junto a las de validación.

## Fusión RGB–térmica y prueba por video

- [Protocolo térmico de M5](thermal_protocol/README.md),
  [validación de A0, A1 y A3–63](thermal_protocol/validation/metrics.csv) y
  [comparación exploratoria de 15 checkpoints en el video 9](thermal_protocol/video9_comparison.csv).
- [Comparación de los checkpoints en el video 9](video9_all_models/comparison.csv).
  Usa los mismos 760 pares y promedia fuego y persona. La etapa auxiliar
  D-Fire se evalúa en fuego. Los conteos de cajas usan confianza 0,25 e IoU 0,50.
- [Comparación de M5 de dos y tres clases](m5_fire_person_thresholds/comparison.csv).
  Los umbrales con presupuesto de falsos positivos se fijaron en el video 1.
- [Inferencia con recortes en el video 1](m5_tiled_validation/comparison.csv).
  Compara el fotograma completo, cuatro recortes y su combinación con los mismos pesos.
- [Ablación de RGB y térmica](rgbt_modality_audit/comparison.csv) y
  [contraste térmico del fuego por video](rgbt_modality_audit/fire_thermal_contrast.csv).
  El contraste se mide en niveles de gris sobre las imágenes disponibles.

## Auditorías de datasets

- [Diagnóstico de FLAME2-DT](flame2_dt/diagnostico.txt) y [conteos por secuencia](flame2_dt/secuencias.csv).
- [Comparación de anotaciones de RGBT-3M, FLAME2-DT y D-Fire](comparacion_anotaciones/diagnostico.txt)
  y [resumen estadístico](comparacion_anotaciones/resumen.json).

Desde la raíz del proyecto, en el entorno `ia`, se pueden regenerar los
inventarios completos, las tablas por imagen y los ejemplos visuales.

```bash
python scripts/audit_flame2_dt.py --root /ruta/Datasets/FLAME2-DT
python scripts/compare_dataset_annotations.py --root /ruta/RGB_IR_RGBT3M_Dataset
```

Para recuperar el canal térmico de FLAME2-DT, usar el
[SDK térmico oficial de DJI 1.4](https://dl.djicdn.com/downloads/dji_thermal_sdk/20221108/dji_thermal_sdk_v1.4_20220929.zip)
extraído, con las bibliotecas Linux x64 y las muestras M2EA.

```bash
dji_sdk_root=/ruta/al/sdk-extraido
LD_LIBRARY_PATH="$dji_sdk_root/tsdk-core/lib/linux/release_x64" \
  python scripts/recover_flame2_thermal.py --root /ruta/Datasets/FLAME2-DT \
  --sdk-root "$dji_sdk_root"
```

La salida incluye los PNG monocromáticos, el ajuste de las paletas y
`paletas_rgb.npz` en `artifacts/flame2_dt_thermal/`. La misma tabla puede
reutilizarse con `--lut-file` y un destino nuevo. La auditoría seleccionó
Rainbow 1 en las cinco secuencias y obtuvo un RMSE por canal de 20,58 al
reaplicar la LUT. Los valores recuperados son índices de visualización.

## IGNITE

El [diagnóstico de preparación](ignite_preparacion/diagnostico.txt), el
[resumen estadístico](ignite_preparacion/resumen.json) y el
[resumen de revisión visual](ignite_preparacion/revision_resumen.json)
documentan los 1.854 pares procesados y las propuestas de focos calientes.

```bash
python scripts/prepare_ignite.py --root /ruta/IGNITE \
  --supplement /ruta/archivos-complementarios
```

El script verifica los archivos contra el manifiesto original y escribe sus
resultados en `reports/ignite_preparacion/` y `artifacts/ignite_candidate_v1/`.
Si todos los pares están en la raíz original, se puede omitir `--supplement`.
Las máscaras vacías quedan fuera de la versión candidata.

## Homogeneización multidominio

El [informe del piloto](dataset_harmonization/README.md) documenta los criterios de anotación, inventarios, revisión visual y exportación de RGBT_Unified_v1 y D-Fire RGB. Las propuestas se revisan localmente y los resultados aprobados se exportan en carpetas nuevas.

El [piloto automatizado](dataset_harmonization_automation/README.md) añade tres detectores, flujo óptico, borradores combinados, revisión priorizada y aprobación de trayectorias con trazabilidad. La validación humana sigue en una etapa separada.
