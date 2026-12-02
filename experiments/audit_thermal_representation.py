"""Auditoría de gris térmico y contraste local en los videos de desarrollo."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import subprocess

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from datos import NAMES
from experiments.train_transfer import load_dataset_stage
from src.transfer_metrics import area_group

PERCENTILES = (5, 50, 95)
ANCHORS = (.15, .50, .85)


def channels(image):
    return int(np.ptp(image, axis=2).max()), float(np.mean(np.ptp(image, axis=2) > 2))


def percentiles(values):
    return [float(v) for v in np.percentile(values, PERCENTILES)]


def bbox_windows(shape, coordinates):
    height, width = shape
    x, y, w, h = coordinates
    left = max(0, math.floor((x-w/2)*width))
    right = min(width, math.ceil((x+w/2)*width))
    top = max(0, math.floor((y-h/2)*height))
    bottom = min(height, math.ceil((y+h/2)*height))
    dx, dy = right-left, bottom-top
    return (left,top,right,bottom), (max(0,left-dx),max(0,top-dy),min(width,right+dx),min(height,bottom+dy))


def local_stats(image, box, outer):
    x,y,r,b = box
    a,c,d,e = outer
    inside = image[y:b,x:r]
    ring = np.concatenate((image[c:y,a:d].ravel(), image[b:e,a:d].ravel(),
                           image[y:b,a:x].ravel(), image[y:b,r:d].ravel()))
    if inside.size and ring.size:
        return np.array([percentiles(inside), percentiles(ring)])


def inspect_video(path):
    raw = subprocess.check_output([
        'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_streams', '-show_format',
        '-of', 'json', str(path),
    ], text=True)
    probe = json.loads(raw)
    stream = probe['streams'][0]
    fields = ('codec_name','width','height','pix_fmt','color_range','color_space','color_transfer','color_primaries','r_frame_rate','duration')
    tags = {**probe.get('format', {}).get('tags', {}), **stream.get('tags', {})}
    meta = {key: stream[key] for key in fields if key in stream}
    meta['tags'] = tags
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, sample_stats = [], []
    for fraction in ANCHORS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int((n-1)*fraction))
        ok, image = cap.read()
        if not ok:
            raise ValueError(f'No se pudo decodificar una muestra de {path.name}')
        frames.append(image)
        deviation, chroma = channels(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        sample_stats.append({'relative_position':fraction, 'max_bgr_difference':deviation,
                             'pixels_chroma_above_2':chroma, 'gray_p05_p50_p95':percentiles(gray)})
    cap.release()
    return {**meta, 'frames_reported': n, 'samples': sample_stats}, frames


def caption(image, title):
    preview = cv2.resize(image, (320, 240))
    return cv2.putText(preview, title, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, .49, (32,240,240), 1, cv2.LINE_AA)


def audit(output):
    source, _, fingerprint, manifest = load_dataset_stage('rgbt3m')
    pairs = json.loads((source/'pairs.json').read_text())
    videos = sorted(set(manifest['train_videos']) | set(manifest['val_videos']))
    if 9 in videos or {row['video_id'] for row in pairs.values()} != set(videos):
        raise ValueError('La auditoría admite solo los videos de desarrollo')
    output.mkdir(parents=True)
    media = Path(manifest['root'])/'videos'
    summaries, details = [], {}
    fig, axes = plt.subplots(len(videos), 2, figsize=(10, 15), constrained_layout=True)
    montage = []
    for i, video in enumerate(videos):
        print(f'Video {video}', flush=True)
        rows = sorted((sid, row) for sid, row in pairs.items() if row['video_id'] == video)
        example_ids = {rows[int((len(rows)-1)*p)][0] for p in ANCHORS}
        hist = np.zeros(256, dtype=np.int64)
        ranges, chroma, max_chroma = [], [], 0
        by_class = {name: [] for name in NAMES.values()}
        sizes = {name: Counter() for name in NAMES.values()}
        for sid, row in rows:
            image = cv2.imread(row['ir'], cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(row['ir'])
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            spread, fraction = channels(image)
            chroma.append(fraction)
            max_chroma = max(max_chroma, spread)
            bins = np.bincount(gray.ravel(), minlength=256)
            hist += bins
            ranges.append(np.searchsorted(bins.cumsum(), [.05*gray.size, .5*gray.size, .95*gray.size]))
            h, w = gray.shape
            label = source/'labels'/row['split']/f'{sid}.txt'
            for line in label.read_text().splitlines():
                cid, *coords = line.split()
                coords = list(map(float, coords))
                name = NAMES[int(cid)]
                sizes[name][area_group(coords[2]*coords[3])] += 1
                stats = local_stats(gray, *bbox_windows((h,w), coords))
                if stats is not None:
                    by_class[name].append(stats)
            if sid in example_ids:
                montage.append(np.hstack([caption(cv2.imread(row['rgb']), sid + ' RGB'),
                                          caption(image, sid + ' IR alineada')]))
        files = {mode: next(path for path in media.iterdir() if path.stem.lower() == f'video{video}_{mode}')
                 for mode in ('rgb','t')}
        media_stats, raw = {}, {}
        for mode, path in files.items():
            media_stats[mode], raw[mode] = inspect_video(path)
        for j, fraction in enumerate(ANCHORS):
            montage.append(np.hstack([caption(raw['rgb'][j], f'Video {video} RGB MP4 {fraction:.0%}'),
                                      caption(raw['t'][j], f'Video {video} IR MP4 {fraction:.0%}')]))
        details[str(video)] = {'files': {mode: path.name for mode, path in files.items()},
                               'video_metadata':media_stats, 'frame_percentile_medians':np.median(ranges,axis=0).tolist(),
                               'max_bgr_difference_jpeg':max_chroma, 'median_chroma_above_2_jpeg':float(np.median(chroma)),
                               'histogram':hist.tolist(), 'bbox_sizes':sizes}
        ax_hist, ax_delta = axes[i]
        ax_hist.plot(np.arange(256), hist/hist.sum(), lw=1)
        ax_hist.set(title=f'Video {video} · histograma térmico', xlim=(0,255))
        for name, stats in by_class.items():
            if not stats:
                continue
            arr = np.stack(stats)
            median_delta = (arr[:,0]-arr[:,1])[:,1]
            tail = arr[:,0]-arr[:,1,1,None]
            ax_delta.hist(median_delta, bins=32, range=(-255,255), density=True, histtype='step', label=name)
            summaries.append({'video':video,'class':name,'boxes':len(arr),
                              **{f'box_p{p:02}': float(np.median(arr[:,0,k])) for k,p in enumerate(PERCENTILES)},
                              **{f'ring_p{p:02}': float(np.median(arr[:,1,k])) for k,p in enumerate(PERCENTILES)},
                              **{f'delta_p{p:02}_vs_ring_p50':float(np.median(tail[:,k])) for k,p in enumerate(PERCENTILES)},
                              'fraction_median_below_ring_by_5':float(np.mean(tail[:,1]<=-5)),
                              'fraction_p95_above_ring_by_5':float(np.mean(tail[:,2]>=5))})
        ax_delta.axvline(0, color='gray', lw=.5)
        ax_delta.set(title=f'Video {video} · mediana en caja menos entorno', xlim=(-200,200))
        ax_delta.legend(fontsize=7)
    fig.savefig(output/'histograms.png', dpi=125)
    plt.close(fig)
    # Las posiciones relativas en los MP4 son muestras visuales y no asumen sincronía entre archivos.
    for i, video in enumerate(videos):
        cv2.imwrite(str(output/f'video{video}_samples.jpg'), np.vstack(montage[i*6:(i+1)*6]))
    (output/'metadata.json').write_text(json.dumps({'dataset_fingerprint':fingerprint,'videos':details},indent=2)+'\n')
    with (output/'box_thermal_percentiles.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(summaries[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(summaries)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    audit(parser.parse_args().output)


if __name__ == '__main__':
    main()
