"""Evaluar una homografía IR→RGB con puntos manuales independientes en FLAME2-DT."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from scripts.review_harmonized import load_review
from src.harmonization_sources import bbox, clipped
from src.transfer_data import digest


def points(rows, width, height, minimum):
    values = np.asarray(rows, dtype=float)
    if (values.ndim != 3 or values.shape[1:] != (2, 2) or len(values) < minimum
            or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any()):
        raise ValueError(f'Se requieren {minimum} pares [[x_RGB,y_RGB],[x_IR,y_IR]] en [0,1]')
    return (values * [width, height]).astype(np.float32)


def evaluate(training, held, width, height):
    rgb, ir = (np.ascontiguousarray(training[:, i]) for i in (0, 1))
    target, source = (np.ascontiguousarray(held[:, i]) for i in (0, 1))
    if any(cv2.contourArea(cv2.convexHull(np.ascontiguousarray(x))) < .06 * width * height for x in (rgb, ir, target, source)):
        raise ValueError('Distribuye los puntos por la escena, tanto para ajuste como para validación')
    if min(np.linalg.norm(a[:, None] - b[None, :], axis=2).min() for a, b in ((rgb, target), (ir, source))) < 3:
        raise ValueError('Los puntos de validación deben ser independientes')
    simpler, _ = cv2.estimateAffinePartial2D(ir, rgb, method=cv2.RANSAC, ransacReprojThreshold=3)
    homography, inliers = cv2.findHomography(ir, rgb, cv2.RANSAC, 3)
    matrices = {'original': np.eye(3)}
    if simpler is not None:
        matrices['similitud'] = np.vstack((simpler, [0, 0, 1]))
    if homography is not None and int(inliers.sum()) >= 5 and inliers.mean() >= .65:
        matrices['homografia'] = homography
    results = {}
    size = (width, height)
    for name, matrix in matrices.items():
        warped = cv2.perspectiveTransform(source[None], matrix)[0]
        errors = np.linalg.norm(warped - target, axis=1)
        mask = cv2.warpPerspective(np.ones((height, width), np.uint8), matrix, size, flags=cv2.INTER_NEAREST)
        results[name] = {'matrix': matrix.tolist(), 'median_px': float(np.median(errors)),
                         'max_px': float(errors.max()), 'coverage': float(mask.mean())}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, default=Path('artifacts/harmonization_auto_v2/pilot.json'))
    parser.add_argument('--id', default='flame2_dt__7_frame_0037')
    parser.add_argument('--points', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    items, _ = load_review(options.pilot)
    item = items[options.id]
    if item['dataset'] != 'flame2_dt' or item['source_split'] != 'train':
        parser.error('Usa un par de entrenamiento de FLAME2-DT')
    data = json.loads(options.points.read_text())
    w, h = item['width'], item['height']
    report = evaluate(points(data['fit'], w, h, 6), points(data['check'], w, h, 4), w, h)
    original = report['original']['median_px']
    eligible = [name for name in ('similitud', 'homografia') if name in report
                and report[name]['median_px'] <= min(4, .75 * original)
                and report[name]['max_px'] <= 10 and report[name]['coverage'] >= .65]
    chosen = eligible[0] if eligible else None
    if chosen == 'similitud' and 'homografia' in eligible and report['homografia']['median_px'] + 1 < report[chosen]['median_px']:
        chosen = 'homografia'
    options.output.mkdir(parents=True)
    layers = {k: cv2.imread(item['paths'][k]) for k in ('rgb', 'thermal_original')}
    panel = [layers['rgb'], layers['thermal_original']]
    for name in ('similitud', 'homografia'):
        if name not in report:
            continue
        preview = cv2.warpPerspective(layers['thermal_original'], np.asarray(report[name]['matrix']), (w,h))
        cv2.putText(preview,name,(10,25),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
        panel.append(preview)
    cv2.imwrite(str(options.output/'comparacion.png'),np.hstack(panel))
    if chosen:
        matrix = np.asarray(report[chosen]['matrix'])
        for key in ('thermal_original','thermal'):
            img = cv2.imread(item['paths'][key],cv2.IMREAD_UNCHANGED)
            cv2.imwrite(str(options.output/f'{key}_registrada.png'),cv2.warpPerspective(img,matrix,(w,h)))
        mapped=[]
        for box in item['originals'].get('ir',[]):
            x1,y1,x2,y2=bbox(box)
            corners=np.float32([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])*[w,h]
            warped=cv2.perspectiveTransform(corners[None],matrix)[0]/[w,h]
            mapped.append({'source_id':box['id'],'class':box['class'],
                           'xyxy':clipped([*warped.min(0),*warped.max(0)])})
        (options.output/'cajas_ir_proyectadas.json').write_text(json.dumps(mapped,indent=2)+'\n')
    (options.output/'registro.json').write_text(json.dumps({'id':item['id'],'selected':chosen,'metrics':report,
        'source_hashes':{key:digest(item['paths'][key]) for key in ('rgb','thermal_original','thermal')}},indent=2)+'\n')


if __name__ == '__main__':
    main()
