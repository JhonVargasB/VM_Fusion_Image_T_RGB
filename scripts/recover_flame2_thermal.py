"""Audita paletas de FLAME2-DT y recupera índices térmicos de 8 bits."""

import argparse
from collections import Counter
import csv
import ctypes
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr


DATASET = Path('/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset/Datasets/FLAME2-DT')
OUTPUT = Path(__file__).resolve().parents[1] / 'artifacts/flame2_dt_thermal'
DJI_NAMES = ('white_hot', 'fulgurite', 'iron_red', 'hot_iron', 'medical', 'arctic',
             'rainbow1', 'rainbow2', 'tint', 'black_hot')
RGB_SPACE = 1 << 24
CHANNEL_SHIFTS = (16, 8, 0)


# Paletas originales y verificación independiente de su orientación.
def sdk_palettes(sdk_root):
    library = sdk_root / 'tsdk-core/lib/linux/release_x64/libdirp.so'
    sdk = ctypes.CDLL(str(library))
    pointer, integer = ctypes.c_void_p, ctypes.c_int32
    sdk.dirp_create_from_rjpeg.argtypes = (pointer, integer, ctypes.POINTER(pointer))
    sdk.dirp_get_pseudo_color_lut.argtypes = (pointer, pointer)
    sdk.dirp_set_pseudo_color.argtypes = (pointer, integer)
    sdk.dirp_process.argtypes = (pointer, pointer, integer)
    sdk.dirp_measure.argtypes = (pointer, pointer, integer)
    sdk.dirp_destroy.argtypes = (pointer,)

    def check(status):
        if status != 0:
            raise RuntimeError(f'DJI Thermal SDK devolvió el código {status}')

    original = None
    checks = []
    samples = sorted((sdk_root / 'dataset/M2EA').glob('*.JPG'))
    if not samples:
        raise ValueError('El SDK debe incluir las muestras R-JPEG de dataset/M2EA')
    for sample in samples:
        content = sample.read_bytes()
        buffer = ctypes.create_string_buffer(content)
        handle = pointer()
        check(sdk.dirp_create_from_rjpeg(buffer, len(content), ctypes.byref(handle)))
        try:
            raw = np.empty((3, len(DJI_NAMES), 256), dtype=np.uint8)
            check(sdk.dirp_get_pseudo_color_lut(handle, raw.ctypes.data))
            tables = raw.transpose(1, 2, 0).copy()
            if original is not None and not np.array_equal(tables, original):
                raise ValueError('Las muestras M2EA devuelven LUT diferentes')
            original = tables
            with Image.open(sample) as image:
                shape = (image.height, image.width)
            white, rainbow = (np.empty((*shape, 3), np.uint8) for _ in range(2))
            for name, image in (('white_hot', white), ('rainbow1', rainbow)):
                check(sdk.dirp_set_pseudo_color(handle, DJI_NAMES.index(name)))
                check(sdk.dirp_process(handle, image.ctypes.data, image.nbytes))
            temperature = np.empty(shape, dtype=np.int16)
            check(sdk.dirp_measure(handle, temperature.ctypes.data, temperature.nbytes))
            table = original[DJI_NAMES.index('rainbow1')]
            distances, indices = cKDTree(table).query(rainbow.reshape(-1, 3), workers=4)
            indices = indices.reshape(shape)
            temperature_cutoffs = np.quantile(temperature, [0.1, 0.9])
            cold, hot = temperature <= temperature_cutoffs[0], temperature >= temperature_cutoffs[1]
            checks.append({
                'sample': sample.name,
                'rainbow1_inverse_temperature_spearman': float(spearmanr(indices.ravel(), temperature.ravel()).statistic),
                'rainbow1_inverse_median_in_coldest_decile': float(np.median(indices[cold])),
                'rainbow1_inverse_median_in_hottest_decile': float(np.median(indices[hot])),
                'rainbow1_sdk_render_rmse_per_rgb_channel': float(np.sqrt(np.mean(distances ** 2) / 3)),
                'white_hot_median_in_coldest_decile': float(np.median(white[..., 0][cold])),
                'white_hot_median_in_hottest_decile': float(np.median(white[..., 0][hot])),
            })
        finally:
            check(sdk.dirp_destroy(handle))
    return dict(zip(('DJI_' + name for name in DJI_NAMES), original)), {
        'library_sha256': hashlib.sha256(library.read_bytes()).hexdigest(),
        'sdk_product_samples': checks,
        'source': 'https://dl.djicdn.com/downloads/dji_thermal_sdk/20221108/dji_thermal_sdk_v1.4_20220929.zip',
        'api': 'dirp_get_pseudo_color_lut',
    }


def opencv_palettes():
    indices = np.arange(256, dtype=np.uint8)
    return {
        name: cv2.applyColorMap(indices, getattr(cv2, name))[:, 0, ::-1].copy()
        for name in dir(cv2) if name.startswith('COLORMAP_')
    }


def rgb_codes(array):
    packed = array.astype(np.uint32)
    return (packed[..., 0] << 16) | (packed[..., 1] << 8) | packed[..., 2]


def rgb_values(codes):
    return ((codes[:, None] >> np.array(CHANNEL_SHIFTS, dtype=np.uint32)) & 255).astype(np.uint8)


def read_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f'Imagen ilegible: {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def scan_colors(paths, sample_stride):
    histogram = np.zeros(1 << 15, dtype=np.int64)
    channel_histograms = np.zeros((3, 256), dtype=np.int64)
    samples = []
    starts = [0]
    for number, path in enumerate(paths):
        rgb = read_rgb(path)
        for channel in range(3):
            channel_histograms[channel] += np.bincount(rgb[..., channel].ravel(), minlength=256)
        quantized = rgb_codes(rgb >> 3)
        compact = ((quantized >> 6) & 0x7C00) | ((quantized >> 3) & 0x03E0) | (quantized & 0x001F)
        histogram += np.bincount(compact.ravel(), minlength=histogram.size)
        row, column = divmod(number % (sample_stride ** 2), sample_stride)
        sample = rgb_codes(rgb[row::sample_stride, column::sample_stride]).ravel()
        samples.append(sample)
        starts.append(starts[-1] + sample.size)
    return histogram, channel_histograms, np.concatenate(samples), np.asarray(starts)


# Ajuste de candidatos sobre la misma rejilla de píxeles de todos los fotogramas.
def rank_palettes(palettes, sampled_codes, starts, sequences):
    distinct, inverse = np.unique(sampled_codes, return_inverse=True)
    colors = rgb_values(distinct)
    counts = np.diff(starts)
    rows, scores = [], {}
    for name, table in palettes.items():
        distance, _ = cKDTree(table).query(colors, workers=4)
        distance2 = distance ** 2
        error2 = np.add.reduceat(distance2[inverse], starts[:-1])
        error = np.add.reduceat(distance[inverse], starts[:-1])
        scores[name] = error2 / (3 * counts)
        for group in ['all', *dict.fromkeys(sequences)]:
            subset = slice(None) if group == 'all' else sequences == group
            rows.append({
                'sequence': group, 'palette': name, 'sampled_pixels': int(counts[subset].sum()),
                'rmse_per_rgb_channel': float(np.sqrt(error2[subset].sum() / (3 * counts[subset].sum()))),
                'mean_euclidean_rgb_error': float(error[subset].sum() / counts[subset].sum()),
            })
    wins = np.argmin(np.stack(list(scores.values())), axis=0)
    winners = np.asarray(list(scores))[wins]
    for row in rows:
        subset = slice(None) if row['sequence'] == 'all' else sequences == row['sequence']
        row['frames_with_lowest_rmse'] = int(np.count_nonzero(winners[subset] == row['palette']))
    return sorted(rows, key=lambda row: (row['sequence'] != 'all', row['sequence'],
                                         row['rmse_per_rgb_channel'])), winners


# Inversión exhaustiva por distancia euclidiana. El caché conserva el RGB completo.
class PaletteInverter:
    def __init__(self, palette):
        self.palette = palette
        self.indices = np.zeros(RGB_SPACE, dtype=np.uint8)
        self.known = np.zeros(RGB_SPACE, dtype=bool)
        self.ambiguous = np.zeros(RGB_SPACE, dtype=bool)
        steps = np.arange(256, dtype=np.int16)
        self.far_apart = np.abs(steps[:, None] - steps) >= 32

    def invert(self, rgb):
        codes = rgb_codes(rgb)
        missing = codes[~self.known[codes]]
        if missing.size:
            colors = np.unique(missing)
            for block in np.array_split(colors, (colors.size + 8191) // 8192):
                distances = cdist(rgb_values(block), self.palette, 'sqeuclidean')
                best = np.argmin(distances, axis=1)
                minimum = distances[np.arange(best.size), best]
                far = np.min(distances, axis=1, where=self.far_apart[best], initial=np.inf)
                self.indices[block] = best
                self.ambiguous[block] = far <= (np.sqrt(minimum) + 5) ** 2
                self.known[block] = True
        return self.indices[codes], self.ambiguous[codes]


def fire_mask(path, shape):
    height, width = shape
    mask = np.zeros(shape, dtype=bool)
    for line in path.read_text().splitlines():
        label, x, y, w, h = map(float, line.split())
        if label != 0 or min(w, h) <= 0:
            continue
        x1, x2 = np.clip([int((x-w/2)*width), int(np.ceil((x+w/2)*width))], 0, width)
        y1, y2 = np.clip([int((y-h/2)*height), int(np.ceil((y+h/2)*height))], 0, height)
        mask[y1:y2, x1:x2] = True
    return mask


def percentile(values, fraction):
    cumulative = np.bincount(values.ravel(), minlength=256).cumsum()
    rank = max(1, int(np.ceil(fraction * cumulative[-1])))
    return int(np.searchsorted(cumulative, rank))


def region_metrics(values, fire, border):
    hot = percentile(values[fire], 0.9) if fire.any() else None
    around = percentile(values[border], 0.9) if border.any() else None
    return {'p01': percentile(values, 0.01), 'p50': percentile(values, 0.5),
            'p95': percentile(values, 0.95), 'fire_p90': hot, 'around_fire_p90': around,
            'fire_p90_minus_around_p90': hot - around if hot is not None and around is not None else None}


def squared_error(rgb, other):
    delta = rgb.astype(np.int32) - other
    return np.sum(delta * delta, axis=2)


def render_sample(path, raw, gray, recovered, restored, error, fire):
    sheet = Image.new('RGB', (5 * 320, 282), (26, 33, 42))
    draw = ImageDraw.Draw(sheet)
    overlay = cv2.applyColorMap(np.uint8(np.minimum(np.sqrt(error), 100) * 2.55),
                                cv2.COLORMAP_INFERNO)[..., ::-1]
    edge = fire & ~cv2.erode(fire.astype(np.uint8), np.ones((3,3), np.uint8)).astype(bool)
    overlay[edge] = [32, 230, 255]
    for i, (name, array) in enumerate(zip(
        ('Original RGB', 'Gris convencional', 'Indice recuperado', 'LUT reaplicada',
         'Error RGB 0-100; borde fuego IR'), (raw, gray, recovered, restored, overlay)
    )):
        panel = Image.fromarray(array).convert('RGB').resize((320, 256), Image.Resampling.BILINEAR)
        sheet.paste(panel, (320*i, 26))
        draw.text((320*i+6, 7), name, fill='white')
    sheet.save(path)


def write_table(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def recover(root, output, paths, groups, palette, winners):
    inverter = PaletteInverter(palette)
    gray_lut = cv2.cvtColor(palette[None, ...], cv2.COLOR_RGB2GRAY).ravel()
    color_charts = np.stack([palette, np.repeat(gray_lut[:, None], 3, axis=1)])
    Image.fromarray(color_charts).resize((768, 100), Image.Resampling.NEAREST).save(output/'lut_y_luminancia.png')
    samples = {g: np.flatnonzero(groups == g)[len(np.flatnonzero(groups == g))//2] for g in dict.fromkeys(groups)}
    rows, histogram = [], np.zeros(256, dtype=np.int64)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    for number, (path, sequence) in enumerate(zip(paths, groups)):
        rgb = read_rgb(path)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        recovered, ambiguous = inverter.invert(rgb)
        reconstructed = palette[recovered]
        error = squared_error(rgb, reconstructed)
        gray_error = squared_error(rgb, palette[gray])
        fire = fire_mask(root/'IR/labels'/f'{path.stem}.txt', recovered.shape)
        around = cv2.dilate(fire.astype(np.uint8), kernel).astype(bool) & ~fire
        target = output/'png'/sequence/f'{path.stem}.png'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(target), recovered, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
            raise OSError(f'No se pudo escribir {target}')
        histogram += np.bincount(recovered.ravel(), minlength=256)
        rows.append({
            'sequence': sequence, 'frame': path.stem, 'png': str(target.relative_to(output)),
            'candidate_with_lowest_sample_rmse': winners[number],
            'pixels': int(recovered.size), 'fire_pixels': int(fire.sum()), 'around_fire_pixels': int(around.sum()),
            'squared_rgb_error_inverse': int(error.sum()), 'squared_rgb_error_grayscale': int(gray_error.sum()),
            'rgb_rmse_inverse': float(np.sqrt(error.mean() / 3)),
            'rgb_rmse_grayscale_recolored': float(np.sqrt(gray_error.mean() / 3)),
            'p95_euclidean_rgb_error_inverse': float(np.sqrt(np.quantile(error, 0.95))),
            'ambiguous_far_index_pixels': int(ambiguous.sum()),
            'ambiguous_far_index_fire_pixels': int(ambiguous[fire].sum()),
            **{f'inverse_{key}': val for key, val in region_metrics(recovered, fire, around).items()},
            **{f'grayscale_{key}': val for key, val in region_metrics(gray, fire, around).items()},
        })
        if number == samples[sequence]:
            render_sample(output/'muestras'/f'{path.stem}.png', rgb, gray, recovered, reconstructed, error, fire)
        if (number + 1) % 128 == 0:
            print(f'PNG escritos: {number + 1}/{len(paths)}', flush=True)

    luminance_differences = gray_lut.astype(np.int16)[None, :] - gray_lut.astype(np.int16)[:, None]
    inversions = int(np.count_nonzero(np.triu(luminance_differences < 0, 1)))
    return rows, histogram, {'luminance_order_inversions': inversions,
                             'total_ordered_lut_pairs': 256 * 255 // 2,
                             'unique_rgb_entries': int(np.unique(palette, axis=0).shape[0])}


def summarize(rows, sequence):
    pixels = sum(row['pixels'] for row in rows)
    fire_pixels = sum(row['fire_pixels'] for row in rows)
    stats = {
        'sequence': sequence, 'frames': len(rows),
        'ambiguous_far_index_fraction': sum(row['ambiguous_far_index_pixels'] for row in rows) / pixels,
        'ambiguous_far_index_fire_fraction': sum(row['ambiguous_far_index_fire_pixels'] for row in rows) /
        fire_pixels if fire_pixels else None,
        'mean_frame_p95_euclidean_rgb_error_inverse': float(np.mean([r['p95_euclidean_rgb_error_inverse'] for r in rows])),
    }
    for name, key in (('inverse', 'squared_rgb_error_inverse'), ('grayscale', 'squared_rgb_error_grayscale')):
        rmse = np.sqrt(sum(row[key] for row in rows) / (3*pixels))
        contrast = [r[f'{name}_fire_p90_minus_around_p90'] for r in rows
                    if r[f'{name}_fire_p90_minus_around_p90'] is not None]
        stats.update({
            f'{name}_rgb_rmse_after_recoloring': float(rmse),
            f'{name}_rgb_psnr_db_after_recoloring': float(20*np.log10(255/rmse)) if rmse else None,
            f'{name}_median_fire_p90': float(np.median([r[f'{name}_fire_p90'] for r in rows
                                                        if r[f'{name}_fire_p90'] is not None])) if contrast else None,
            f'{name}_median_scene_p95': float(np.median([r[f'{name}_p95'] for r in rows])),
            f'{name}_median_hotspot_contrast': float(np.median(contrast)) if contrast else None,
            f'{name}_hotspot_contrast_positive': sum(value > 0 for value in contrast),
            f'{name}_hotspot_contrast_negative': sum(value < 0 for value in contrast),
            f'{name}_hotspot_evaluable': len(contrast),
        })
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DATASET)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    lut_input = parser.add_mutually_exclusive_group(required=True)
    lut_input.add_argument('--sdk-root', type=Path,
                           help='SDK DJI v1.4 extraído, con bibliotecas Linux x64 y muestras M2EA')
    lut_input.add_argument('--lut-file', type=Path,
                           help='Paletas DJI previamente extraídas y guardadas en paletas_rgb.npz')
    parser.add_argument('--sample-stride', type=int, default=6)
    parser.add_argument('--limit-per-sequence', type=int, help='Prueba rápida sobre los primeros fotogramas de cada grupo')
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if (root == output or root in output.parents or output in root.parents or args.sample_stride < 1
            or args.limit_per_sequence is not None and args.limit_per_sequence < 1):
        parser.error('El destino debe ser independiente del dataset y los argumentos numéricos deben ser positivos')
    if output.exists() and any(output.iterdir()):
        parser.error(f'Usa un destino vacío para conservar los resultados existentes: {output}')
    paths = []
    count = Counter()
    for path in sorted((root/'IR/images').glob('*.jpg')):
        match = re.fullmatch(r'(\d+)_frame_\d+', path.stem)
        if match and (args.limit_per_sequence is None or count[match[1]] < args.limit_per_sequence):
            paths.append(path)
            count[match[1]] += 1
    if not paths:
        parser.error(f'No hay térmicos en {root / "IR/images"}')
    groups = np.array([f.stem.split('_')[0] for f in paths])
    palettes = opencv_palettes()
    sdk = None
    if args.sdk_root:
        official, sdk = sdk_palettes(args.sdk_root.resolve())
    else:
        with np.load(args.lut_file) as saved:
            official = {key: saved[key] for key in ('DJI_' + name for name in DJI_NAMES)}
        if any(table.shape != (256, 3) or table.dtype != np.uint8 for table in official.values()):
            parser.error('Cada LUT DJI debe tener forma (256, 3) y tipo uint8')
        sdk = {'lut_archive': str(args.lut_file.resolve()),
               'lut_archive_sha256': hashlib.sha256(args.lut_file.read_bytes()).hexdigest()}
    palettes.update(official)
    (output/'muestras').mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(2)
    color_histogram, channel_histograms, samples, starts = scan_colors(paths, args.sample_stride)
    print(f'Colores inventariados en {len(paths)} fotogramas', flush=True)
    ranking, winners = rank_palettes(palettes, samples, starts, groups)
    selected = ranking[0]['palette']
    print(f'Mejor ajuste global: {selected}', flush=True)
    write_table(output/'ajuste_paletas.csv', ranking)
    np.savez_compressed(output/'distribucion_colores.npz', joint_rgb_5bit=color_histogram,
                        channel_histograms=channel_histograms)
    np.savez_compressed(output/'paletas_rgb.npz', **palettes)
    rows, levels, curve = recover(root, output, paths, groups, palettes[selected], winners)
    summaries = [summarize(rows, 'all'), *(summarize([r for r in rows if r['sequence'] == group], group)
                                         for group in count)]
    write_table(output/'metricas_fotogramas.csv', rows)
    write_table(output/'metricas_secuencias.csv', summaries)
    occupied = np.argsort(-color_histogram)[:20]
    (output/'resumen.json').write_text(json.dumps({
        'source': str(root), 'selected_palette': selected, 'sdk': sdk,
        'versions': {'numpy': np.__version__, 'opencv': cv2.__version__},
        'frames_by_sequence': dict(count), 'sample_stride': args.sample_stride,
        'palette_candidates': len(palettes), 'palette_order': curve,
        'rgb_5bit_occupied_bins': int(np.count_nonzero(color_histogram)),
        'highest_frequency_rgb_5bit_bins': [
            {'rgb_lower_edges': [int((idx >> shift & 31) * 8) for shift in (10, 5, 0)],
             'pixels': int(color_histogram[idx])} for idx in occupied
        ],
        'recovered_index_histogram': levels.tolist(), 'metrics': summaries,
        'limitations': [
            'Índices de la paleta de visualización. Sin grados ni escala radiométrica entre fotogramas.',
            'Contraste P90 dentro de cajas térmicas de fuego frente a un anillo exterior de 12 píxeles.',
            'Ambigüedad: existe índice a 32 pasos o más con error RGB a menos de 5 unidades del mínimo.',
            'La reaplicación de la LUT mide consistencia de color. Las muestras radiométricas del SDK verifican la polaridad de la LUT.',
        ],
    }, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
