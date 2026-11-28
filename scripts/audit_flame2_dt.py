"""Auditoría de solo lectura del mirror FLAME2-DT de ObjEarth."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw


FUSED = 'RGB_IR_fuse_labels'
RGB_ONLY = 'RGB+RGB_labels'
RGB_IR = 'RGB+RGB_IR_labels'
FRAME = re.compile(r'(?P<sequence>\d+)_frame_(?P<frame>\d+)')
EXPECTED_FILES = 16641


def audit_download(root):
    cache = root.parent / '.cache/huggingface/download' / root.name
    files = {str(p.relative_to(root)): p for p in root.rglob('*') if p.is_file()}
    meta = {str(p.relative_to(cache)).removesuffix('.metadata'): p for p in cache.rglob('*.metadata')}
    groups, commits, checks = Counter(), Counter(), Counter()
    digests, invalid, empty = {}, [], []
    size = 0
    for name, path in sorted(files.items()):
        content = path.read_bytes()
        size += len(content)
        groups[str(Path(name).parent)] += 1
        if not content:
            empty.append(name)
        digest = hashlib.sha256(content).hexdigest()
        digests[name] = digest
        if name not in meta:
            continue
        commit, etag, *_ = meta[name].read_text().splitlines()
        commits[commit] += 1
        if len(etag) == 40:
            git_hash = hashlib.sha1(f'blob {len(content)}\0'.encode())
            git_hash.update(content)
            observed = git_hash.hexdigest()
            checks['git_blob_sha1'] += 1
        else:
            observed = digest
            checks['sha256'] += 1
        if observed != etag:
            invalid.append(name)
    return {
        'expected_files': EXPECTED_FILES, 'files': len(files), 'bytes': size,
        'files_by_folder': dict(sorted(groups.items())), 'empty_files': empty,
        'cached_commits': dict(commits), 'verified_by': dict(checks),
        'without_metadata': sorted(files.keys() - meta.keys()),
        'missing_local': sorted(meta.keys() - files.keys()), 'hash_mismatch': invalid,
        'incomplete_files': [str(p.relative_to(cache)) for p in cache.rglob('*.incomplete')],
    }, digests


def index(folder, extension):
    return {p.stem: p for p in folder.glob(f'*{extension}') if FRAME.fullmatch(p.stem)}


def border_excess(x, y, w, h):
    return max(0, w/2 - x, x + w/2 - 1), max(0, h/2 - y, y + h/2 - 1)


def read_boxes(path):
    rows, issues = [], []
    for line_no, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        fields = line.split()
        try:
            label, x, y, w, h = (float(v) for v in fields)
        except ValueError:
            issues.append((line_no, 'formato'))
            continue
        if not all(math.isfinite(v) for v in (label, x, y, w, h)) or label not in (0, 1):
            issues.append((line_no, 'clase o valor inválido'))
            continue
        if w <= 0 or h <= 0:
            issues.append((line_no, 'área no positiva'))
        if max(border_excess(x, y, w, h)) > 1e-6:
            issues.append((line_no, 'caja fuera de imagen'))
        rows.append((int(label), x, y, w, h))
    return rows, issues


def box_stats(files, root):
    counts, issues, labels, area = Counter(), [], {}, defaultdict(list)
    duplicates = empty = 0
    max_excess_px = 0.0
    affected_images = 0
    for stem, path in sorted(files.items()):
        rows, bad = read_boxes(path)
        labels[stem] = Counter(rows)
        counts.update(row[0] for row in rows)
        duplicates += len(rows) - len(labels[stem])
        empty += not rows
        largest_excess_px = 0.0
        for cid, x, y, w, h in rows:
            area[cid].append(w * h)
            dx, dy = border_excess(x, y, w, h)
            if max(dx, dy) > 1e-6:
                largest_excess_px = max(largest_excess_px, 640 * dx, 512 * dy)
        affected_images += largest_excess_px > 0
        max_excess_px = max(max_excess_px, largest_excess_px)
        issues.extend((str(path.relative_to(root)), n, reason) for n, reason in bad)
    return {'files': len(files), 'boxes_by_class': dict(counts), 'exact_duplicate_boxes': duplicates,
            'empty_labels': empty, 'invalid_rows': issues,
            'images_with_border_excess': affected_images, 'max_border_excess_px_at_640x512': max_excess_px,
            'area_fraction_p10_p50_p90': {k: np.quantile(v, [0.1, 0.5, 0.9]).tolist()
                                            for k, v in sorted(area.items())}}, labels


def phash(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    thumb = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    block = cv2.dct(thumb)[:8, :8].flatten()[1:]
    return int.from_bytes(np.packbits(block > np.median(block)).tobytes(), 'big')


def decode(paths, thermal=False):
    modes, sizes, hashes, errors = Counter(), Counter(), {}, []
    identical = color = 0
    pixel_fractions, p95_spreads = [], []
    for key, path in sorted(paths.items()):
        try:
            with Image.open(path) as image:
                image.load()
                modes[image.mode] += 1
                sizes[f'{image.width}x{image.height}'] += 1
                array = np.asarray(image.convert('RGB'))
        except (OSError, ValueError) as exc:
            errors.append((str(path), str(exc)))
            continue
        hashes[key] = phash(array)
        if thermal:
            spread = array.max(axis=2) - array.min(axis=2)
            identical += not spread.any()
            # Un margen de 2 reduce las diferencias de redondeo JPEG.
            pixel_fractions.append(float(np.mean(spread > 2)))
            p95_spreads.append(float(np.percentile(spread, 95)))
            color += pixel_fractions[-1] >= 0.01
    result = {'decoded': len(hashes), 'modes': dict(modes), 'sizes': dict(sizes), 'decode_errors': errors}
    if thermal and hashes:
        result.update(exactly_grayscale_images=identical, images_with_color_in_at_least_1pct_of_pixels=color,
                      fraction_pixels_with_spread_over_2_p10_p50_p90=np.quantile(pixel_fractions, [.1,.5,.9]).tolist(),
                      image_p95_channel_spread_p10_p50_p90=np.quantile(p95_spreads, [.1,.5,.9]).tolist())
    return result, hashes


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def sequence_data(images, phashes, digests, root):
    def info(stem):
        fields = FRAME.fullmatch(stem)
        return int(fields['sequence']), int(fields['frame'])

    by_sequence = defaultdict(lambda: defaultdict(list))
    for split, names in images.items():
        for stem, path in names.items():
            group, frame = info(stem)
            by_sequence[group][split].append((frame, stem, path))
    rows, neighbors, shared_hashes = [], [], []
    for group, data in sorted(by_sequence.items()):
        train = sorted(data['train'])
        val = sorted(data['val'])
        train_hash = {digests[str(p.relative_to(root))] for _, _, p in train}
        val_hash = {digests[str(p.relative_to(root))] for _, _, p in val}
        shared_hashes.extend(train_hash & val_hash)
        gaps = []
        near = 0
        for frame, stem, _ in val:
            if not train:
                continue
            other, train_stem, _ = min(train, key=lambda row: abs(row[0] - frame))
            gaps.append(abs(frame - other))
            available = [sid for _, sid, _ in train if ('train', sid) in phashes]
            nearest_hash = min(((phashes['val', stem] ^ phashes['train', sid]).bit_count(), sid)
                               for sid in available) if ('val', stem) in phashes and available else (None, None)
            if nearest_hash[0] is not None and nearest_hash[0] <= 4:
                near += 1
            neighbors.append({'sequence': group, 'validation_frame': stem, 'nearest_train_index': train_stem,
                              'frame_index_gap': gaps[-1], 'nearest_train_phash': nearest_hash[1],
                              'phash_hamming': nearest_hash[0]})
        frame_numbers = [number for number, *_ in train + val]
        rows.append({'sequence': group, 'frames_total': len(frame_numbers), 'train': len(train), 'val': len(val),
                     'first_number': min(frame_numbers), 'last_number': max(frame_numbers),
                     'val_with_train_neighbor_at_gap_1': gaps.count(1),
                     'median_gap': float(np.median(gaps)) if gaps else None,
                     'val_with_rgb_phash_distance_le_4': near, 'identical_rgb_hashes_between_splits': len(train_hash & val_hash)})
    return rows, neighbors, len(set(shared_hashes))


def save_samples(output, rgb, ir, labels, root):
    groups = defaultdict(list)
    for key in sorted(rgb):
        groups[key[1].split('_')[0]].append(key)
    samples = []
    width, height = 320, 256
    for annotation in (False, True):
        chosen = [keys[len(keys)//3] for keys in groups.values()] if annotation else [
            key for keys in groups.values() for key in (keys[len(keys)//5], keys[len(keys)*4//5])
        ]
        cols = 2 if annotation else 3
        canvas = Image.new('RGB', (cols * width, 26 + len(chosen) * (height + 22)), (27, 35, 44))
        draw = ImageDraw.Draw(canvas)
        titles = ('RGB', 'Termica') if annotation else ('RGB', 'Termica', 'Superposicion: RGB verde, termica magenta')
        for i, title in enumerate(titles):
            draw.text((i*width + 8, 7), title, fill='white')
        for i, key in enumerate(chosen):
            split, stem = key
            with Image.open(rgb[key]) as vis, Image.open(ir[key]) as thermal:
                frames = [vis.convert('RGB').resize((width, height)), thermal.convert('RGB').resize((width, height))]
            if annotation:
                boxes, _ = read_boxes(labels[key])
                for frame, ids in zip(frames, ((0, 1), (0,))):
                    layer = ImageDraw.Draw(frame)
                    for cid in ids:
                        largest = sorted((b for b in boxes if b[0] == cid), key=lambda b: -b[3]*b[4])[:4]
                        for _, x, y, w, h in largest:
                            box = ((x-w/2)*width, (y-h/2)*height, (x+w/2)*width, (y+h/2)*height)
                            color = '#ff9b45' if cid == 0 else '#69e6ff'
                            layer.rectangle(box, outline=color, width=2)
                            layer.text((box[0]+2, box[1]+1), 'fuego' if cid == 0 else 'humo', fill=color)
            else:
                gray_vis, gray_ir = [cv2.equalizeHist(np.asarray(f.convert('L'))) for f in frames]
                frames.append(Image.fromarray(np.stack((gray_ir,gray_vis,gray_ir), axis=-1)))
                samples.append({'split':split,'frame':stem,'rgb':str(rgb[key].relative_to(root)),
                                'thermal':str(ir[key].relative_to(root))})
            y = 26 + i*(height+22)
            draw.text((8, y+4), f'{stem} | {split}', fill='white')
            for j, frame in enumerate(frames):
                canvas.paste(frame, (j*width, y+22))
        canvas.save(output / ('muestras_etiquetas.jpg' if annotation else 'muestras_alineacion.jpg'), quality=92)
    return samples


def audit(root, output):
    output.mkdir(parents=True, exist_ok=True)
    download, digests = audit_download(root)
    print(f"Verificados {download['files']} archivos contra la caché local.", flush=True)
    variants = {
        'ir': index(root/'IR/labels', '.txt'),
        'rgb': index(root/RGB_ONLY/'RGB/labels', '.txt'),
        'rgb_ir': index(root/RGB_IR/RGB_IR/'labels', '.txt'),
    }
    label_report, label_sets = {}, {}
    for name, files in variants.items():
        label_report[name], label_sets[name] = box_stats(files, root)
    modality_files = {'rgb': {}, 'ir': {}, 'labels': {}}
    split_alignment = {}
    for split in ('train', 'val'):
        files = {key:index(root/FUSED/folder/split, ext) for key,folder,ext in (
            ('rgb','images','.jpg'), ('ir','image','.jpg'), ('labels','labels','.txt'))}
        common = files['rgb'].keys() & files['ir'].keys() & files['labels'].keys()
        split_alignment[split] = {'paired':len(common),
                                  'unpaired':{k:sorted(v.keys()-common) for k,v in files.items()}}
        for name, paths in files.items():
            modality_files[name][split] = paths
        label_report[f'fused_{split}'], label_sets[f'fused_{split}'] = box_stats(files['labels'], root)
    rgb, ir, labels = [{(split,stem):path for split,paths in part.items() for stem,path in paths.items()}
                       for part in modality_files.values()]
    ir_original = index(root/'IR/images', '.jpg')
    rgb_original = index(root/RGB_ONLY/'RGB/images', '.jpg')
    rgb_ir_original = index(root/RGB_IR/RGB_IR/'images', '.jpg')
    def equal(path_a, path_b):
        return path_b is not None and digests[str(path_a.relative_to(root))] == digests[str(path_b.relative_to(root))]

    comparisons = {
        'fused_rgb_matches_rgb_original': sum(equal(p,rgb_original.get(stem)) for (_,stem),p in rgb.items()),
        'fused_rgb_matches_rgb_ir_original': sum(equal(p,rgb_ir_original.get(stem)) for (_,stem),p in rgb.items()),
        'fused_ir_matches_ir_original': sum(equal(p,ir_original.get(stem)) for (_,stem),p in ir.items()),
        'fused_labels_match_rgb_ir': sum(equal(p,variants['rgb_ir'].get(stem)) for (_,stem),p in labels.items()),
        'fused_labels_match_ir_plus_rgb_multiset': sum(
            label_sets[f'fused_{split}'][stem] == label_sets['ir'].get(stem, Counter()) + label_sets['rgb'].get(stem, Counter())
            for split,stem in labels
        ),
    }
    rgb_report, rgb_hash = decode(rgb)
    ir_report, _ = decode(ir, thermal=True)
    sequences, neighbors, exact = sequence_data(modality_files['rgb'], rgb_hash, digests, root)
    write_csv(output/'secuencias.csv', sequences)
    write_csv(output/'vecinos_train_val.csv', neighbors)
    boundary_by_split = {}
    for modality in ('rgb', 'ir'):
        train_hashes, val_hashes = (
            {digests[str(p.relative_to(root))] for p in modality_files[modality][split].values()}
            for split in ('train', 'val')
        )
        boundary_by_split[modality] = len(train_hashes & val_hashes)
    originals = {
        'download': download, 'pair_inventory': split_alignment, 'copies': comparisons,
        'class_file': (root/'IR/labels/classes.txt').read_text().splitlines(),
        'label_audit': label_report, 'rgb': rgb_report, 'thermal': ir_report,
        'same_stem_in_both_splits': sorted(modality_files['rgb']['train'].keys() & modality_files['rgb']['val'].keys()),
        'exact_hashes_between_splits_by_modality': boundary_by_split,
        'exact_rgb_hashes_within_any_prefix': exact,
        'sequences': sequences,
        'alignment_samples': save_samples(output,
             {k:rgb[k] for k in rgb.keys() & ir.keys() & labels.keys()}, ir, labels, root),
    }
    (output/'dataset_audit.json').write_text(json.dumps(originals, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    print(output/'dataset_audit.json', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.home()/'Datasets/FLAME2-DT')
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parents[1]/'reports/flame2_dt')
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if not root.is_dir() or root == output or root in output.parents:
        parser.error('Comprueba el directorio de origen y elige una salida fuera del dataset')
    audit(root, output)
