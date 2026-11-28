#!/usr/bin/env python3
"""Audita RGBT-3M y genera reportes, sin modificar los datos originales.

Uso: python comprobacion.py [--show]
Dependencias: numpy, Pillow y matplotlib.
RGBT_DATA_ROOT permite cambiar la ruta del dataset.
"""

import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show", action="store_true", help="Mostrar las figuras además de guardarlas.")
    args = parser.parse_args()
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")

    # Preparación de datos — YOLO11n RGB–térmico
    # 1. Entorno y rutas
    from pathlib import Path
    from collections import Counter, defaultdict
    import csv
    import hashlib
    import importlib.metadata
    import json
    import os
    import platform
    import re
    import sys
    import numpy as np
    from PIL import Image
    import matplotlib.pyplot as plt

    PROJECT = Path(__file__).resolve().parent
    ROOT = Path(os.environ.get("RGBT_DATA_ROOT", "/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset")).expanduser().resolve()
    DEV, HOLDOUT = ROOT / "RGBT-3M", ROOT / "holdout_video9"
    REPORTS = PROJECT / "artifacts" / "preparation"
    GROUPS = ("rgb", "ir", "labels_all", "labels_no_smoke")
    SPLITS = ("train", "test")  # Split heredado test = validación en el paper.
    CLASSES = {0: "smoke", 1: "fire", 2: "person"}
    REDUCED = {0: "fire", 1: "person"}
    PATTERN = re.compile(r"video(\d+)_frame_(\d+)")
    env = {"python": sys.version, "platform": platform.platform(),
           **{name: importlib.metadata.version(name) for name in ("numpy", "Pillow", "matplotlib")}}
    print(json.dumps(env, indent=2))
    for folder in (DEV, HOLDOUT, ROOT / "videos"):
        assert folder.is_dir(), f"Ruta no disponible: {folder}"
    print("Dataset:", ROOT)

    # 2. Inventario y aislamiento
    records, seen = [], set()
    for split in SPLITS:
        groups = {}
        for group in GROUPS:
            folder = DEV / group / split
            assert folder.is_dir(), folder
            suffix = ".jpg" if group in GROUPS[:2] else ".txt"
            files = sorted(p for p in folder.iterdir() if p.is_file() and p.name != "classes.txt")
            assert all(p.suffix.lower() == suffix for p in files), f"Archivo inesperado: {folder}"
            groups[group] = {p.stem: p for p in files}
            assert len(groups[group]) == len(files)
        stems = set(groups["rgb"])
        assert all(set(paths) == stems for paths in groups.values()), f"Pares incompletos: {split}"
        for stem in sorted(stems):
            match = PATTERN.fullmatch(stem)
            assert match, stem
            video_id, frame_id = map(int, match.groups())
            assert video_id != 9, "Fuga: video9 en desarrollo."
            assert stem not in seen, f"Muestra repetida entre splits: {stem}"
            seen.add(stem)
            records.append({"sample_id": stem, "video_id": video_id, "frame_id": frame_id,
                            "source_split": split,
                            **{group: groups[group][stem].relative_to(ROOT).as_posix() for group in GROUPS}})
        print(split, len(stems), "pares")
    assert len(records) == 10460, f"El inventario cambió: {len(records)}"
    assert not list(DEV.rglob("video9_*"))
    assert not list((ROOT / "videos").glob("video9_*"))
    reserved = None
    for group in GROUPS:
        names = {p.stem for p in (HOLDOUT / group).glob("video9_frame_*")}
        assert len(names) == 760
        if reserved is None:
            reserved = names
        assert reserved == names, f"Holdout incompleto: {group}"
    assert seen.isdisjoint(reserved)
    assert {p.name for p in (HOLDOUT / "videos").iterdir() if p.is_file()} == {"video9_RGB.MP4", "video9_T.mp4"}
    with (HOLDOUT / "manifest.csv").open(newline="") as handle:
        moves = list(csv.DictReader(handle))
    assert len(moves) == 3042
    for row in moves:
        current = ROOT / row["reserved_path"]
        assert current.is_file() and current.stat().st_size == int(row["bytes"]), current
        assert not (ROOT / row["original_path"]).exists()
    print("Pares de desarrollo:", len(records), "| Prueba final aislada:", len(reserved))

    # 3. Auditoría de etiquetas YOLO
    label_errors = []
    remap_errors = []

    def read_boxes(path, classes):
        boxes = []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            fields = line.split()
            assert len(fields) == 5, (path, number, "Se esperan 5 columnas")
            values = np.array([float(x) for x in fields])
            assert np.isfinite(values).all(), (path, number, "NaN/Inf")
            cls, x, y, w, h = values
            assert cls == int(cls) and int(cls) in classes, (path, number, cls)
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                label_errors.append({"path": path.relative_to(ROOT).as_posix(),
                                     "line": number, "values": values.tolist(),
                                     "reason": "Coordenadas fuera de rango o dimensiones no positivas"})
            boxes.append((int(cls), float(x), float(y), float(w), float(h)))
        return boxes

    labels, borders, class_warnings = {}, [], []
    stats = defaultdict(Counter)
    for group, expected in (("labels_all", CLASSES), ("labels_no_smoke", REDUCED)):
        for split in SPLITS:
            path = DEV / group / split / "classes.txt"
            actual = [x.strip() for x in path.read_text().splitlines() if x.strip()]
            if actual != list(expected.values()):
                class_warnings.append({"path": path.relative_to(ROOT).as_posix(),
                                       "actual": actual, "expected": list(expected.values())})
    for rec in records:
        boxes = read_boxes(ROOT / rec["labels_all"], CLASSES)
        reduced = read_boxes(ROOT / rec["labels_no_smoke"], REDUCED)
        expected = [(cls-1, *coords) for cls, *coords in boxes if cls != 0]
        if sorted(expected) != sorted(reduced):
            remap_errors.append(rec["sample_id"])
        labels[rec["sample_id"]] = boxes
        counts = stats[rec["video_id"]]
        counts["pairs"] += 1
        counts[rec["source_split"]] += 1
        counts["empty_all"] += int(not boxes)
        counts["empty_no_smoke"] += int(not reduced)
        for cls, name in CLASSES.items():
            count = sum(box[0] == cls for box in boxes)
            counts[name] += count
            counts["images_with_" + name] += int(count > 0)
        for cls, x, y, w, h in boxes:
            if min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
                borders.append({"sample_id": rec["sample_id"], "box": [cls, x, y, w, h]})
    print("Errores de etiquetas:", len(label_errors), "| Errores de remapeo:", len(remap_errors))
    print("Primeros errores:", json.dumps(label_errors[:5], indent=2))
    print("Cajas fuera de bordes:", len(borders))
    print("Advertencias de classes.txt:", json.dumps(class_warnings, indent=2))

    # 4. Distribución por video y clase
    videos = sorted(stats)
    columns = ("pairs", "train", "test", "smoke", "fire", "person", "empty_no_smoke")
    print("video | " + " | ".join(columns))
    for video in videos:
        print(str(video) + " | " + " | ".join(str(stats[video][key]) for key in columns))
    print("\nImágenes con presencia de cada clase:")
    for video in videos:
        print(f"video{video}:", {name: stats[video]["images_with_" + name] for name in CLASSES.values()})
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].bar([str(v) for v in videos], [stats[v]["pairs"] for v in videos])
    axes[0].set(xlabel="Video", ylabel="Pares RGB–IR", title="Desarrollo por secuencia")
    positions = np.arange(len(videos))
    for index, name in enumerate(CLASSES.values()):
        axes[1].bar(positions + (index-1)*0.25, [stats[v][name] for v in videos], width=0.25, label=name)
    axes[1].set(xticks=positions, xticklabels=videos, xlabel="Video", ylabel="Objetos", title="Anotaciones por clase")
    axes[1].legend()
    plt.tight_layout()
    REPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "distribucion.png", dpi=120, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    # 5. Lectura completa y verificación de canales térmicos
    image_stats = {group: {"images": 0, "sizes": Counter(), "modes": Counter()} for group in GROUPS[:2]}
    equal_channels, max_difference, different_examples = 0, 0, []
    for index, rec in enumerate(records, 1):
        for group in GROUPS[:2]:
            with Image.open(ROOT / rec[group]) as im:
                assert im.format == "JPEG" and im.mode == "RGB", (rec[group], im.format, im.mode)
                assert im.size == (640, 480), (rec[group], im.size)
                array = np.asarray(im)
                assert array.shape == (480, 640, 3)
                image_stats[group]["images"] += 1
                image_stats[group]["sizes"][str(im.size)] += 1
                image_stats[group]["modes"][im.mode] += 1
                if group == "ir":
                    identical = (np.array_equal(array[..., 0], array[..., 1])
                                 and np.array_equal(array[..., 0], array[..., 2]))
                    equal_channels += int(identical)
                    difference = int(np.max(np.ptp(array.astype(np.int16), axis=2)))
                    max_difference = max(max_difference, difference)
                    if not identical and len(different_examples) < 10:
                        different_examples.append(rec["sample_id"])
        if index % 1000 == 0:
            print(f"Auditados {index}/{len(records)} pares", flush=True)
    redundant = equal_channels == len(records)
    print(json.dumps(image_stats, indent=2))
    print("IR con canales exactamente iguales:", equal_channels, "/", len(records))
    print("Máxima diferencia:", max_difference)
    print("Ejemplos no idénticos:", different_examples)
    print("Redundancia exacta en desarrollo:", redundant)

    # 6. Inspección visual
    from matplotlib.patches import Rectangle

    colors = {0: "deepskyblue", 1: "orange", 2: "lime"}
    fig, axes = plt.subplots(len(videos), 2, figsize=(12, 4*len(videos)), squeeze=False)
    for row, video in enumerate(videos):
        candidates = [rec for rec in records if rec["video_id"] == video]
        rec = candidates[len(candidates)//2]
        for col, group in enumerate(GROUPS[:2]):
            ax = axes[row, col]
            with Image.open(ROOT / rec[group]) as im:
                ax.imshow(np.asarray(im))
            for cls, x, y, w, h in labels[rec["sample_id"]]:
                if group == "ir" and cls == 0:
                    continue
                left, top = (x-w/2)*640, (y-h/2)*480
                ax.add_patch(Rectangle((left, top), w*640, h*480, fill=False,
                                       edgecolor=colors[cls], linewidth=1.5))
                ax.text(left, top, CLASSES[cls], color=colors[cls], fontsize=8,
                        bbox={"facecolor": "black", "alpha": 0.5, "pad": 1})
            ax.set_title(f'{rec["sample_id"]} — {group.upper()}')
            ax.axis("off")
    plt.tight_layout()
    REPORTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(REPORTS / "ejemplos_rgb_ir.png", dpi=120, bbox_inches="tight")
    if args.show:
        plt.show()
    plt.close(fig)

    # 7. Entradas de 1, 3, 4 y 6 canales
    rec = records[0]
    with Image.open(ROOT / rec["rgb"]) as im:
        rgb = np.asarray(im).astype(np.float32) / 255.0
    with Image.open(ROOT / rec["ir"]) as im:
        ir = np.asarray(im).astype(np.float32) / 255.0
    if redundant:
        thermal = ir[..., :1]
        inputs = {"A_RGB_3": rgb, "B_T_1": thermal,
                  "C_RGBT_4": np.concatenate((rgb, thermal), axis=-1),
                  "D_RGBT_6": np.concatenate((rgb, ir), axis=-1)}
        for name, array in inputs.items():
            chw = np.ascontiguousarray(array.transpose(2, 0, 1))
            assert np.isfinite(chw).all() and 0 <= chw.min() <= chw.max() <= 1
            print(name, "CHW:", chw.shape, "float32 MiB:", round(chw.nbytes / 2**20, 3))
        print("4 canales requieren 2/3 de los bytes de entrada de 6, a igual dtype.")
        print("Esto no implica 33,3 % menos latencia total del modelo.")
    else:
        print("Redundancia no confirmada: definir conversión térmica antes de crear entradas de 1 y 4 canales.")

    # 8. Reportes reproducibles
    REPORTS.mkdir(parents=True, exist_ok=True)
    manifest = REPORTS / "development_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    summary = {"dataset_root": str(ROOT), "development_pairs": len(records),
               "holdout_video": 9, "holdout_pairs": len(reserved),
               "future_split_status": "pending_by_video", "environment": env,
               "per_video": {str(k): dict(v) for k, v in sorted(stats.items())},
               "images": image_stats, "ir_identical_channels": equal_channels,
               "ir_exact_redundancy": redundant, "ir_max_difference": max_difference,
               "class_file_warnings": class_warnings, "border_warnings": borders,
               "label_errors": label_errors, "remap_errors": remap_errors,
               "training_ready": False,
               "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (REPORTS / "audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Reportes:", manifest, REPORTS / "audit_summary.json", sep="\n")

    # 9. Decisiones pendientes antes del entrenamiento

if __name__ == "__main__":
    main()
