"""Mediciones independientes de sincronía, registro y candidatos térmicos."""

import cv2
import numpy as np

from src.harmonization_sources import area, clipped, iou, overlap


SIZE = (160, 120)


def features(image):
    gray = cv2.resize(image, SIZE, interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    smooth = cv2.GaussianBlur(gray, (5, 5), 0)
    gx, gy = cv2.Scharr(smooth, -1, 1, 0), cv2.Scharr(smooth, -1, 0, 1)
    edges = np.minimum(np.hypot(gx, gy), 5) / 5
    # Autosemejanza local: se compara estructura antes que intensidad entre sensores.
    distances = np.stack([cv2.blur((smooth - np.roll(smooth, (dy, dx), axis=(0, 1))) ** 2, (3, 3))
                          for dx, dy in ((3, 0), (0, 3), (-3, 0), (0, -3))], axis=-1)
    descriptor = np.exp(-distances / (distances.mean(axis=2, keepdims=True) + .0001))
    return np.dstack((gray, edges, descriptor)).astype(np.float32)


def similarity(rgb, ir, matrix):
    warped = cv2.warpAffine(ir, matrix, SIZE, borderValue=-1.)
    valid = (warped[:, :, 0] >= 0) & (ir[:, :, 0] > .012)
    valid[:8] = valid[-8:] = False
    valid[:, :8] = valid[:, -8:] = False
    if valid.sum() < .53 * valid.size:
        return np.zeros(3)
    a, b = rgb[valid], warped[valid]
    counts = np.bincount(np.minimum((a[:, 0] * 24).astype(int), 23) * 24 +
                         np.minimum((b[:, 0] * 24).astype(int), 23), minlength=576).reshape(24, 24)
    joint = counts / counts.sum()
    expected = joint.sum(0)[None, :] * joint.sum(1)[:, None]
    active = joint > 0
    information = (joint[active] * np.log(joint[active] / expected[active])).sum()
    ae, be = a[:, 1] - a[:, 1].mean(), b[:, 1] - b[:, 1].mean()
    edges = (ae @ be) / max(1e-8, np.linalg.norm(ae) * np.linalg.norm(be))
    structural = np.mean(np.abs(a[:, 2:] - b[:, 2:]))
    return np.array([information, edges, 1 - structural])


def transform(params):
    dx, dy, angle, ratio = params
    matrix = cv2.getRotationMatrix2D((SIZE[0] / 2, SIZE[1] / 2), angle, ratio)
    matrix[:, 2] += (dx, dy)
    return matrix


def spread(matrix, width, height):
    scale = np.diag([width / SIZE[0], height / SIZE[1], 1])
    affine = np.vstack((matrix, [0, 0, 1]))
    return (scale @ affine @ np.linalg.inv(scale))[:2]


def estimate(rgb, ir):
    a, b = features(rgb), features(ir)
    base = (0., 0., 0., 1.)
    shift, response = cv2.phaseCorrelate(b[:, :, 1].copy(), a[:, :, 1].copy())
    phase = (float(np.clip(shift[0], -16, 16)), float(np.clip(shift[1], -12, 12)), 0., 1.)
    tests = {}
    names = ('mutual_information', 'edge_correlation', 'local_self_similarity')

    def score(params):
        if params not in tests:
            tests[params] = similarity(a, b, transform(params))
        return tests[params]

    before = score(base)
    limits = (20., 15., 7., .12)
    runs = {}
    for index, name in enumerate(names):
        initial = [base, phase, (-8., 0., 0., 1.), (8., 0., 0., 1.), (0., -6., 0., 1.), (0., 6., 0., 1.)]
        best = max(initial, key=lambda params: score(params)[index])
        for factor in (1., .5):
            for axis, step in enumerate((5., 4., 3., .055)):
                choices = [best]
                for direction in (-1, 1):
                    proposal = list(best)
                    proposal[axis] += direction * step * factor
                    if abs(proposal[axis] - base[axis]) <= limits[axis]:
                        choices.append(tuple(proposal))
                best = max(choices, key=lambda params: score(params)[index])
        runs[name] = {'params':list(best),'metrics':dict(zip(names,score(best).tolist()))}
    # La validación por puntos queda fuera del ajuste y de la selección del candidato.
    weights = np.array([.05, .08, .04])
    winner = max((tuple(row['params']) for row in runs.values()),
                 key=lambda params: np.sum(np.clip((score(params) - before) / weights, -2, 2)))
    offsets = [np.linalg.norm(np.array(row['params'][:2]) - winner[:2]) for row in runs.values()]
    matrix = spread(transform(winner), rgb.shape[1], rgb.shape[0])
    return {'before':dict(zip(names, before.tolist())), 'after':dict(zip(names, score(winner).tolist())),
            'methods':runs, 'phase_response':float(response), 'parameters_preview':list(winner),
            'translation_full_px':[winner[0]*rgb.shape[1]/SIZE[0],winner[1]*rgb.shape[0]/SIZE[1]],
            'matrix_ir_to_rgb':matrix.tolist(), 'max_method_translation_disagreement_preview_px':float(max(offsets))}


def reprojection(matrix, pairs, shape):
    points = np.asarray(pairs, dtype=float)
    if points.shape[0] < 4 or points.shape[1:] != (2, 2) or not np.isfinite(points).all():
        raise ValueError('Se requieren cuatro correspondencias independientes RGB e IR')
    if (points < 0).any() or (points > 1).any():
        raise ValueError('Usa coordenadas normalizadas')
    wh = np.array(shape[::-1])
    rgb, ir = points[:, 0] * wh, points[:, 1] * wh
    moved = ir @ np.asarray(matrix)[:, :2].T + np.asarray(matrix)[:, 2]
    a,b = np.linalg.norm(ir-rgb,axis=1), np.linalg.norm(moved-rgb,axis=1)
    hull = cv2.contourArea(cv2.convexHull(rgb.astype(np.float32))) / np.prod(wh)
    return {'points':len(rgb),'coverage':float(hull),'before_px':a.tolist(),'after_px':b.tolist(),
            'before_median_px':float(np.median(a)),'after_median_px':float(np.median(b)),
            'after_max_px':float(b.max())}


def gate_registration(result, sync_ok, anchors, shape):
    if not sync_ok:
        return False,'sin_sincronia_verificada'
    if not anchors:
        return False,'sin_puntos_independientes'
    check = reprojection(result['matrix_ir_to_rgb'],anchors,shape)
    result['independent_landmarks'] = check
    if (check['coverage'] < .06 or check['after_median_px'] > 4 or check['after_max_px'] > 10 or
        check['after_median_px'] > .75*check['before_median_px'] or
        check['before_median_px']-check['after_median_px']<1 or
        result['max_method_translation_disagreement_preview_px']>6):
        return False,'error_residual_o_desacuerdo'
    return True,'apta_en_este_fotograma'


def motion_series(capture, fps, start, seconds=7., hz=5):
    capture.set(cv2.CAP_PROP_POS_FRAMES, round(fps*start))
    stride=max(1,round(fps/hz))
    previous=None
    output=[]
    for _ in range(round(hz*seconds)):
        ok,frame=capture.read()
        if not ok:
            break
        gray=cv2.resize(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(112,84),interpolation=cv2.INTER_AREA)
        current=cv2.Canny(gray,40,100).astype(np.float32)/255
        if previous is not None:
            shift,response=cv2.phaseCorrelate(previous.copy(),current.copy())
            output.append(float(np.linalg.norm(np.clip(shift,-12,12)) * max(0,response)))
        previous=current
        for _ in range(stride-1):
            if not capture.grab():
                break
    return np.asarray(output),stride/fps


def time_alignment(rgb_path, ir_path):
    rgb,ir=(cv2.VideoCapture(str(p)) for p in (rgb_path,ir_path))
    try:
        fps=[cap.get(cv2.CAP_PROP_FPS) for cap in (rgb,ir)]
        counts=[int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in (rgb,ir)]
        if min(fps)<=0 or min(counts)<=0:
            return {'status':'videos_ilegibles','usable_automatic':False}
        duration=np.asarray(counts)/fps
        windows=[]
        for fraction in (.17,.49,.81):
            start=max(0,(min(duration)-7)*fraction)
            a,ta=motion_series(rgb,fps[0],start)
            b,tb=motion_series(ir,fps[1],start)
            best=[]
            if min(len(a),len(b))>=22:
                for lag in range(-7,8):
                    t=np.arange(7,len(a)-7)*ta
                    z=t+lag*.2
                    select=(z>=0)&(z<=(len(b)-1)*tb)
                    x=a[7:len(a)-7][select]
                    y=np.interp(z[select],np.arange(len(b))*tb,b)
                    if len(x)>8 and min(x.std(),y.std())>.025:
                        best.append((float(np.corrcoef(x,y)[0,1]),lag))
            best.sort(reverse=True)
            if best:
                peak,lag=best[0]
                rival=max((r for r,l in best[1:] if abs(l-lag)>1),default=-1.)
                windows.append({'at_seconds':start,'ir_minus_rgb_seconds':lag*.2,'correlation':peak,
                                'margin':peak-rival,'usable':peak>=.70 and peak-rival>=.10 and abs(lag)<7})
            else:
                windows.append({'at_seconds':start,'usable':False})
        usable=[w['ir_minus_rgb_seconds'] for w in windows if w['usable']]
        stable=len(usable)==3 and np.ptp(usable)<.21
        return {'fps':fps,'frames':counts,'duration_seconds':duration.tolist(),'windows':windows,
                'usable_automatic':False,'status':'evidencia_consistente_para_revisar' if stable else 'no_concluyente',
                'candidate_offset_seconds':float(np.median(usable)) if stable else None,
                'sampling_resolution_seconds':.2}
    finally:
        rgb.release()
        ir.release()


def candidates(thermal, domain, dn=None):
    h,w = thermal.shape
    flat = thermal.astype(np.float32)
    mean = cv2.boxFilter(flat,-1,(25,25))
    deviation = np.sqrt(np.maximum(9,cv2.boxFilter(flat*flat,-1,(25,25))-mean*mean))
    local = (flat-mean)/deviation
    foreground=thermal>6
    interior=thermal[foreground]
    if not interior.size:
        return []
    masks={}
    if dn is not None:
        masks['ignite_80c']=dn.astype(np.float32)*.04-273.15>=80
    masks['bright_local']=(flat>=max(18,np.percentile(interior,98))) & (local>1.35)
    if domain=='rgbt3m':
        masks['dark_local']=(flat<=np.percentile(interior,3)) & (local<-1.8)
    rows=[]
    for method, mask in masks.items():
        binary=mask.astype(np.uint8)
        if method!='ignite_80c':
            binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
        count,labels,stats,_=cv2.connectedComponentsWithStats(binary,connectivity=8)
        kept=sorted(range(1,count),key=lambda c:-stats[c,4])
        for component in kept:
            x,y,bw,bh,pixels=map(int,stats[component])
            if pixels < (2 if method=='ignite_80c' else 6) or pixels>.12*w*h:
                continue
            box=[x/w,y/h,(x+bw)/w,(y+bh)/h]
            if any(iou(box,other['xyxy'])>=.85 for other in rows):
                continue
            row={'id':f'audit-hot:{len(rows)+1}','xyxy':box,'pixels':pixels,'method':method,
                 'class':'hot_region','decision':'indeterminate','drawn_on':'thermal'}
            if dn is not None:
                selection=(labels[y:y+bh,x:x+bw]==component) & mask[y:y+bh,x:x+bw]
                if selection.any():
                    row['max_c']=round(float(dn[y:y+bh,x:x+bw][selection].max())*.04-273.15,2)
            rows.append(row)
            if len(rows)>=32:
                return rows
    return rows


def compare_boxes(regions, originals, detectors):
    fire=[b for b in originals if b['class']=='fire']
    duplicates=[(a['id'],b['id']) for i,a in enumerate(originals) for b in originals[i+1:]
                if a['class']==b['class'] and iou(a['xyxy'],b['xyxy'])>=.85]
    for row in regions:
        box=row['projected_xyxy'] if 'projected_xyxy' in row else row['xyxy']
        best=max(fire,key=lambda b:iou(box,b['xyxy']),default=None)
        geometry={'no_overlap':True,'low_iou':False,'size_ratio_region_to_box':None}
        if best:
            target=best['xyxy']
            common,_=overlap(box,target)
            ratio=area(box)/max(1e-10,area(target))
            distance=np.linalg.norm((np.array(box[:2])+box[2:]-np.array(target[:2])-target[2:])/2)
            geometry={'nearest_original':best['id'],'iou':iou(box,target),'no_overlap':common==0,
                      'low_iou':common>0 and iou(box,target)<.25,'center_distance_normalized':float(distance),
                      'size_ratio_region_to_box':ratio}
        row['geometry']=geometry
        row['rgb_detector_evidence']=[{'method':d['method'],'iou':round(iou(box,d['xyxy']),4),
                                        'confidence':d.get('confidence')} for d in detectors
                                      if d['class']=='fire' and iou(box,d['xyxy'])>=.15]
    return {'duplicates':duplicates,'thermal_candidates':len(regions),
            'possible_uncovered_thermal_regions':sum(r['geometry']['no_overlap'] for r in regions),
            'possible_displacement_or_size_disagreement':sum(r['geometry']['low_iou'] for r in regions),
            'rgb_evidence_regions':sum(bool(r['rgb_detector_evidence']) for r in regions)}
