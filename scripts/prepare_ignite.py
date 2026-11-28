"""Audita IGNITE y exporta candidatos YOLO de focos calientes sin entrenar."""

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import yaml


PROJECT = Path(__file__).resolve().parents[1]
SOURCE = Path('/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset/IGNITE')
KEYS = ('rgb_file_name', 'thermal_tiff_file_name', 'mask_80c_file_name',
        'thermal_file_name', 'overlay_file_name')
MODES = ('raw8', 'fixed_10_190', 'global_p01_p99', 'frame_p01_p99')
SELECTED = 'close5_min16'
PROPOSALS = {
    'raw_min8': ('raw', 8), 'raw_min16': ('raw', 16), 'raw_min32': ('raw', 32),
    'open3_min16': ('open3', 16), 'close5_min16': ('close5', 16),
    'open3_close5_min16': ('open3_close5', 16), 'group9_min16': ('group9', 16),
}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def stats(values):
    if not len(values):
        return {}
    points = (0, 1, 10, 25, 50, 75, 90, 95, 99, 100)
    return {f'p{p:02d}': float(v) for p, v in zip(points, np.percentile(values, points))}


def temperatures(hist):
    a = hist.cumsum()
    return {f'p{p:02d}': round(int(np.searchsorted(a, max(1, int(np.ceil(a[-1]*p/100)))))*.04-273.15, 2)
            for p in (0, 1, 10, 25, 50, 75, 90, 95, 99, 100)}


def verify(source, supplement):
    checksums = {}
    for line in (source/'checksums.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name] = digest
    complete, incomplete = [], []
    counts = defaultdict(Counter)
    ids = set()
    for line in (source/'metadata.jsonl').read_text().splitlines():
        item = json.loads(line)
        group = item['sequence_id']
        key = f'{group}_{item["aligned_id"]}'
        if key in ids:
            raise ValueError(f'ID repetido en el manifiesto: {key}')
        ids.add(key)
        counts[group]['expected'] += 1
        files = {}
        for field in KEYS:
            name = Path(item[field])
            if name.is_absolute() or '..' in name.parts:
                raise ValueError(f'Ruta inesperada en el manifiesto: {name}')
            observed = False
            for origin, base in (('original', source), ('auxiliary', supplement)):
                if base is None:
                    continue
                path = base/name
                if not path.is_file():
                    continue
                observed = True
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                if digest == checksums[name.as_posix()]:
                    files[field] = path
                    counts[group][f'files_verified_{origin}'] += 1
                    break
            if field not in files:
                incomplete.append({'sequence': group, 'id': key, 'file': name.as_posix(),
                                   'reason': 'checksum_mismatch' if observed else 'missing'})
        if len(files) == len(KEYS):
            complete.append((key, item, files))
            counts[group]['complete'] += 1
    return complete, incomplete, dict(counts)


def read_images(files):
    with Image.open(files['thermal_tiff_file_name']) as im:
        dn = np.array(im)
    with Image.open(files['mask_80c_file_name']) as im:
        indexed = np.array(im)
    t = indexed == 1
    rgb = cv2.imread(str(files['rgb_file_name']), cv2.IMREAD_COLOR)
    if (dn.dtype != np.uint16 or rgb is None or rgb.shape[:2] != dn.shape
            or indexed.shape != dn.shape or indexed.max() > 1 or not np.array_equal(t, dn >= 8829)):
        raise ValueError(f'Par radiométrico o máscara inconsistente: {files}')
    return dn, rgb, t


def temperature_bounds(percentiles):
    return tuple((percentiles[f'p{p:02d}']+273.15)/.04 for p in (1, 99))


def thermal_normalizations(values, raw8, global_bounds):
    def linear(a, low, high):
        return np.rint(np.clip((a.astype(np.float32)-low)/max(1, high-low), 0, 1)*255).astype(np.uint8)
    frame_bounds = np.percentile(values, (1,99))
    fixed_bounds = tuple((c+273.15)/.04 for c in (10,190))
    bounds = (fixed_bounds, global_bounds, frame_bounds)
    outputs = dict(zip(MODES, (raw8, *(linear(values,*lim) for lim in bounds))))
    ref = dict(zip(MODES, (8829//256, *(int(linear(np.array([8829]),*lim)[0]) for lim in bounds))))
    return outputs, ref


def edge_gradient(gray):
    g = cv2.GaussianBlur(gray.astype(np.float32), (5,5), 1)
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(dx, dy)
    return np.clip(magnitude/max(1e-6,float(np.percentile(magnitude,95))),0,1)


def registration(rgb, dn, hot):
    """Proxy de traslación con gradientes en cuadrantes, fuera de la máscara caliente."""
    shape = (320,256)
    gray = cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),shape,interpolation=cv2.INTER_AREA)
    low, high = np.percentile(dn[::4,::4], (5,95))
    thermal = cv2.resize(np.clip(dn,low,high).astype(np.float32),shape,interpolation=cv2.INTER_AREA)
    a,b = edge_gradient(gray),edge_gradient(thermal)
    exclusion = cv2.dilate(cv2.resize(hot.astype(np.uint8),shape,interpolation=cv2.INTER_NEAREST),
                           np.ones((11,11),np.uint8)).astype(bool)
    estimates = []
    radius, half = 12, 33
    for y in (72,184):
        for x in (84,236):
            tile = b[y-half:y+half,x-half:x+half]
            mask = np.uint8(~exclusion[y-half:y+half,x-half:x+half])
            if mask.mean()<.65 or tile[mask.astype(bool)].std()<.055:
                continue
            search = a[y-half-radius:y+half+radius,x-half-radius:x+half+radius]
            surface = cv2.matchTemplate(search, tile, cv2.TM_CCORR_NORMED, mask=mask)
            if not np.isfinite(surface).all():
                continue
            _, peak, _, (col,row) = cv2.minMaxLoc(surface)
            if col in (0,2*radius) or row in (0,2*radius):
                continue
            relaxed = surface.copy()
            relaxed[max(0,row-2):row+3,max(0,col-2):col+3] = -1
            margin = peak - float(relaxed.max())
            if peak>=.45 and margin>=.015:
                estimates.append(((col-radius)*2,(row-radius)*2,peak,float(surface[radius,radius]),margin))
    common={'registration_tiles':len(estimates),'registration_dx':None,'registration_dy':None,
            'registration_px':None,'registration_tile_spread_px':None,'registration_peak':None,'registration_zero':None}
    if len(estimates)<2:
        return common
    estimates = np.array(estimates)
    dx,dy = med = np.median(estimates[:,:2],axis=0)
    spread = np.linalg.norm(estimates[:,:2]-med,axis=1).max()
    common.update(registration_tile_spread_px=float(spread))
    if spread<=6:
        common.update(registration_dx=float(dx), registration_dy=float(dy), registration_px=float(np.linalg.norm(med)),
                      registration_peak=float(np.median(estimates[:,2])),registration_zero=float(np.median(estimates[:,3])))
    return common


def methods(mask):
    mask = mask.astype(np.uint8)
    k3,k5,k9 = [cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n)) for n in (3,5,9)]
    opened = cv2.morphologyEx(mask,cv2.MORPH_OPEN,k3)
    transformed = {
        'raw':mask, 'open3':opened, 'close5':cv2.morphologyEx(mask,cv2.MORPH_CLOSE,k5),
        'open3_close5':cv2.morphologyEx(opened,cv2.MORPH_CLOSE,k5), 'group9':cv2.dilate(mask,k9),
    }
    by_operation = {}
    for name,img in transformed.items():
        _,groups,boxes,_ = cv2.connectedComponentsWithStats(img, connectivity=8)
        regions = []
        for label,(x,y,w,h,_) in enumerate(boxes[1:],1):
            if w*h<8:
                continue
            core = (groups[y:y+h,x:x+w]==label)&(mask[y:y+h,x:x+w]!=0)
            yy,xx = np.nonzero(core)
            if len(xx)<8:
                continue
            x1,x2,y1,y2 = x+xx.min(),x+xx.max()+1,y+yy.min(),y+yy.max()+1
            regions.append((int(x1),int(y1),int(x2),int(y2),int(len(xx))))
        by_operation[name]=regions
    return {name:[box for box in by_operation[op] if box[-1]>=area] for name,(op,area) in PROPOSALS.items()}


def box_metrics(box,w,h):
    x1,y1,x2,y2,count = box
    area=(x2-x1)*(y2-y1)
    flags=[]
    if count<32 or min(x2-x1,y2-y1)<5:
        flags.append('pequena')
    if count/area<.45:
        flags.append('relleno_bajo')
    if x1==0 or y1==0 or x2==w or y2==h:
        flags.append('borde')
    if area/(w*h)>.15:
        flags.append('muy_extensa')
    return area,count/area,flags


def audit_figures(report, histograms, comparisons, box_areas):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes=plt.subplots(1,2,figsize=(12,4), layout='constrained')
    x=np.arange(65536)*.04-273.15
    for label,hist in histograms.items():
        active=hist>0
        axes[0].plot(x[active],hist[active]/hist.sum(),label=label)
    axes[0].axvline(80,color='black',ls=':',label='80 °C')
    axes[0].set(xlabel='Temperatura FLIR (°C)',ylabel='Fracción por nivel',yscale='log')
    axes[0].legend()
    for label,values in comparisons.items():
        axes[1].plot(np.array(values)*100,(0,.10,.25,.50,.75,.90,.99,1),
                     marker='.',ls='--',label=label)
    requested=np.sort(box_areas)*100
    axes[1].plot(requested,np.arange(1,len(requested)+1)/len(requested),label='IGNITE candidato',linewidth=2)
    axes[1].set(xlabel='Área de caja (% de imagen)',ylabel='Distribución acumulada',xscale='log')
    axes[1].legend(fontsize=8)
    fig.savefig(report/'temperatura_y_areas.png',dpi=150)
    plt.close(fig)


def image_pair(rgb,dn):
    thermal = np.rint(np.clip((dn.astype(np.float32)*.04-283.15)/180,0,1)*255).astype(np.uint8)
    return rgb, cv2.applyColorMap(thermal,cv2.COLORMAP_INFERNO)


def draw_samples(report, samples, entries):
    for sequence, items in samples.items():
        fig=Image.new('RGB',(1120,253*len(items)+24),'#202833')
        draw=ImageDraw.Draw(fig)
        font=ImageFont.truetype('DejaVuSans.ttf',12)
        for i,(key,files,boxes) in enumerate(items):
            dn,rgb,_ = read_images(files)
            for j,image in enumerate(image_pair(rgb,dn)):
                for k,(x1,y1,x2,y2,_) in enumerate(boxes,1):
                    cv2.rectangle(image,(x1,y1),(x2-1,y2-1),(120,250,60),2)
                    if k<=20:
                        cv2.putText(image,str(k),(x1,max(10,y1-3)),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,225,170),1)
                image=cv2.resize(image,(280,224))
                fig.paste(Image.fromarray(image[...,::-1]),(j*280,24+i*253))
            for j, title in enumerate(('RGB','Térmica, 10–190 °C')):
                draw.text((j*280+3,4),title,fill='white',font=font)
            for j, mode in enumerate(('raw_min16','group9_min16'),2):
                image=rgb.copy()
                for x1,y1,x2,y2,_ in entries[key][mode]:
                    cv2.rectangle(image,(x1,y1),(x2-1,y2-1),(120,250,60),2)
                fig.paste(Image.fromarray(cv2.resize(image,(280,224))[...,::-1]),(j*280,24+i*253))
                draw.text((j*280+3,4),mode,fill='white',font=font)
            draw.text((5,250+i*253),f'{key} · {SELECTED} · {len(boxes)} cajas',fill='white',font=font)
        fig.save(report/f'cajas_{sequence}.jpg',quality=92)


def sample_for_review(report, candidates, lookup):
    rng=np.random.default_rng(412)
    sample=[]
    grouped=defaultdict(list)
    for row in candidates:
        grouped[row['sequence']].append(row)
    font=ImageFont.truetype('DejaVuSans.ttf',12)
    for seq,rows in sorted(grouped.items()):
        indices=rng.choice(len(rows),min(12,len(rows)),replace=False)
        fig=Image.new('RGB',(960,6*142),'#202833')
        draw=ImageDraw.Draw(fig)
        for i,index in enumerate(indices):
            row=rows[index]
            seq_code=f'{seq}-{i+1:02}'
            sample.append({'sample':seq_code,**row,'population_sequence':len(rows)})
            dn,rgb,hot=read_images(lookup[row['frame']])
            x1,y1,x2,y2=(row[k] for k in ('x1','y1','x2','y2'))
            cx,cy=(x1+x2)//2,(y1+y2)//2
            halfx,halfy=max(28,(x2-x1)//2+18),max(24,(y2-y1)//2+18)
            crop=np.s_[max(0,cy-halfy):cy+halfy,max(0,cx-halfx):cx+halfx]
            for j,im in enumerate(image_pair(rgb,dn)):
                cv2.rectangle(im,(x1,y1),(x2-1,y2-1),(110,255,60),1)
                if j==1:
                    contours,_=cv2.findContours(hot.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                    cv2.drawContours(im,contours,-1,(235,200,100),1)
                # Miniatura de contexto antes del recorte de cada sensor.
                panel=cv2.resize(im[crop],(164,112))
                context=cv2.resize(im,(74,60))
                px=(i%2)*480+j*240
                py=(i//2)*142
                fig.paste(Image.fromarray(panel[...,::-1]),(px,py))
                fig.paste(Image.fromarray(context[...,::-1]),(px+164,py))
            draw.text(((i%2)*480+4,(i//2)*142+114),
                      f'{seq_code} · {row["frame"][-15:]} · caliente {row["hot_fill"]:.2f} · {row["flags"]}',
                      fill='white',font=font)
        fig.save(report/f'revision_{seq}.jpg',quality=92)
    write_csv(report/'muestra_revision.csv',sample)


def run(source,supplement,report,derived):
    report.mkdir(parents=True,exist_ok=True)
    derived.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(2)
    entries,missing,counts=verify(source,supplement)
    print(f'IGNITE: {len(entries)} pares completos verificados',flush=True)
    if missing:
        write_csv(report/'archivos_por_completar.csv',missing)
    else:
        (report/'archivos_por_completar.csv').unlink(missing_ok=True)
    if not entries:
        raise ValueError('No hay pares completos para la auditoría')
    hist=defaultdict(lambda:np.zeros(65536,dtype=np.int64))
    for key,item,files in entries:
        with Image.open(files['thermal_tiff_file_name']) as t:
            dn=np.asarray(t)
            hist[item['sequence_id']]+=np.bincount(dn.ravel(),minlength=65536)
    hist['all']=sum(hist.values())
    bounds=temperature_bounds(temperatures(hist['all']))
    normalization_hist=defaultdict(lambda:np.zeros(256,dtype=np.int64))
    rows, proposals, candidates, manifest, selected_areas = [],[],[],[],[]
    method_areas=defaultdict(list)
    pairs={}
    sampled={}
    samples=defaultdict(list)
    lookup={}
    for key,item,files in entries:
        dn,rgb,hot=read_images(files)
        h,w=dn.shape
        seq=item['sequence_id']
        n=int(hot.sum())
        if n!=item['mask_positive_pixels']:
            raise ValueError(f'Discrepancia de conteo de máscara: {key}')
        raw=cv2.imread(str(files['thermal_tiff_file_name']),cv2.IMREAD_GRAYSCALE)
        mapped,ref=thermal_normalizations(dn,raw,bounds)
        metrics={'frame':key,'sequence':seq,'hot_pixels':n,'hot_fraction':n/hot.size}
        for mode,image in mapped.items():
            if image.dtype!=np.uint8:
                raise ValueError(f'Salida incompatible {mode}')
            sample=image[::4,::4]
            normalization_hist[mode]+=np.bincount(sample.ravel(),minlength=256)
            metrics.update({f'{mode}_gray_at_80c':ref[mode],
                            f'{mode}_p95_p05':float(np.ptp(np.percentile(sample,(5,95)))),
                            f'{mode}_distinct_levels':int(np.unique(image).size)})
        metrics['raw8_equals_dn_shift8_fraction']=float(np.mean(raw==dn>>8))
        metrics.update(registration(rgb,dn,hot))
        rows.append(metrics)
        by_method=methods(hot) if n else {k:[] for k in PROPOSALS}
        for mode,boxes in by_method.items():
            areas=[(x2-x1)*(y2-y1) for x1,y1,x2,y2,_ in boxes]
            method_areas[mode].extend(a/(h*w) for a in areas)
            covered=sum(b[-1] for b in boxes)
            proposals.append({'frame':key,'sequence':seq,'method':mode,'boxes':len(boxes),'area_sum_px':sum(areas),
                              'retained_hot_pixels':covered,'hot_pixels':n,
                              'median_area_fraction':float(np.median(areas)/(h*w)) if areas else None})
        chosen=by_method[SELECTED]
        manifest.append({'frame':key,'sequence':seq,'rgb_source':str(files['rgb_file_name']),
                         'thermal_source':str(files['thermal_tiff_file_name']),
                         'status':'propuesta_no_validada' if chosen else 'debajo_area_minima' if n else 'mascara_vacia_desconocida',
                         'boxes':len(chosen)})
        if not chosen:
            continue
        for folder in ('images/candidates','labels/candidates','thermal'):
            (derived/folder).mkdir(parents=True,exist_ok=True)
        target_rgb=derived/'images/candidates'/f'{key}.png'
        target_ir=derived/'thermal'/f'{key}.png'
        target_txt=derived/'labels/candidates'/f'{key}.txt'
        if not target_rgb.is_symlink():
            target_rgb.symlink_to(files['rgb_file_name'])
        if target_rgb.resolve()!=files['rgb_file_name'].resolve():
            raise ValueError(f'Vínculo previo incompatible: {target_rgb}')
        if not cv2.imwrite(str(target_ir),mapped['fixed_10_190']):
            raise OSError(f'No se pudo escribir {target_ir}')
        lab=[]
        for i,(x1,y1,x2,y2,count) in enumerate(chosen,1):
            a,fill,flags=box_metrics(chosen[i-1],w,h)
            selected_areas.append(a/(h*w))
            candidates.append({'frame':key,'sequence':seq,'box':i,'x1':x1,'y1':y1,'x2':x2,'y2':y2,
                               'hot_pixels':count,'hot_fill':fill,'area_fraction':a/(h*w),'width_fraction':(x2-x1)/w,
                               'height_fraction':(y2-y1)/h,'flags':'|'.join(flags)})
            lab.append(f'0 {(x1+x2)/(2*w):.8f} {(y1+y2)/(2*h):.8f} {(x2-x1)/w:.8f} {(y2-y1)/h:.8f}')
        target_txt.write_text('\n'.join(lab)+'\n')
        pairs[key]={'rgb':str(files['rgb_file_name']),'ir':str(target_ir),'label':str(target_txt)}
        lookup[key]=files
        # Tres tamaños de frente por secuencia, con ejemplos separados.
        level = 0 if n/hot.size<.02 else 1 if n/hot.size<.15 else 2
        if (seq,level) not in sampled:
            sampled[seq,level]=True
            sampled[key]=by_method
            samples[seq].append((key,files,chosen))
        if len(rows)%256==0:
            print(f'Procesados {len(rows)}/{len(entries)}',flush=True)
    write_csv(report/'metricas_fotogramas.csv',rows)
    write_csv(report/'comparacion_morfologia.csv',proposals)
    write_csv(report/'cajas_candidatas.csv',candidates)
    write_csv(derived/'manifiesto.csv',manifest)
    (derived/'pairs.json').write_text(json.dumps(pairs,indent=2)+'\n')
    (derived/'ignite_auditoria.yaml').write_text(yaml.safe_dump({
        'path':str(derived),'train':'images/candidates','rgbt_pairs':str(derived/'pairs.json'),
        'channels':4,'experiment':'C','names':{0:'foco_caliente_candidato'},
    }))
    per_sequence={}
    for seq in [*sorted(counts),'all']:
        subset=[r for r in rows if seq=='all' or r['sequence']==seq]
        reg=[r['registration_px'] for r in subset if r['registration_px'] is not None]
        selected_rows=[r for r in candidates if seq=='all' or r['sequence']==seq]
        per_frame=Counter(r['frame'] for r in selected_rows)
        per_sequence[seq]={'alignment':{'accepted':len(reg),'frames':len(subset),'displacement_px':stats(reg)},
                           'temperature_c':temperatures(hist[seq]),
                           'candidate_area_fraction':stats([r['area_fraction'] for r in selected_rows]),
                           'candidate_count_positive_frames':stats(list(per_frame.values()))}
        calibration = source/seq/'metadata/transform.json'
        if calibration.is_file():
            data = json.loads(calibration.read_text())
            anchors = {key:item['selected'] for key,item in data['anchors'].items()} if 'anchors' in data else {'single':data['selected']}
            per_sequence[seq]['alignment']['published_anchor_center_error_px'] = {
                key:anchor['pad_center_error_px'] for key,anchor in anchors.items()
                if 'pad_center_error_px' in anchor
            }
    method_summary={}
    for mode in PROPOSALS:
        subset=[r for r in proposals if r['method']==mode]
        sizes=[r['median_area_fraction'] for r in subset if r['median_area_fraction'] is not None]
        count=[r['boxes'] for r in subset]
        method_summary[mode]={'boxes':sum(count),'positive_frames':sum(n>0 for n in count),
                              'boxes_per_frame':stats(count),'mean_boxes_per_frame':float(np.mean(count)),
                              'mean_boxes_per_frame_with_candidates':float(np.mean([n for n in count if n])),
                              'frame_median_area_fraction':stats(sizes),
                              'box_area_fraction':stats(method_areas[mode]),
                              'hot_pixel_retention':sum(r['retained_hot_pixels'] for r in subset)/sum(r['hot_pixels'] for r in subset),
                              'box_area_over_hot_pixel_area':sum(r['area_sum_px'] for r in subset)/sum(r['hot_pixels'] for r in subset)}
    norm_summary={}
    for mode,histogram in normalization_hist.items():
        prob=histogram[histogram>0]/histogram.sum()
        norm_summary[mode]={'levels':int((histogram>0).sum()),'entropy_bits':float(-(prob*np.log2(prob)).sum()),
                            'sample_fraction_zero':float(histogram[0]/histogram.sum()),
                            'sample_fraction_255':float(histogram[-1]/histogram.sum()),
                            'gray_at_80c':stats([r[f'{mode}_gray_at_80c'] for r in rows]),
                            'frame_p95_minus_p05':stats([r[f'{mode}_p95_p05'] for r in rows])}
    compare=json.loads((PROJECT/'reports/comparacion_anotaciones/resumen.json').read_text())['variants']
    references={}
    for key in ('RGBT-3M/all','FLAME2-DT/RGB','FLAME2-DT/IR','FLAME2-DT/fuse'):
        src=compare[key]
        references[key]={'fire_geometry':src['geometry']['fuego'],'fire_counts':src['counts']['fuego']}
    charts={k:[v['fire_geometry']['area_fraction'][p] for p in ('p00','p10','p25','p50','p75','p90','p99','p100')]
            for k,v in references.items()}
    # Se publican los percentiles de referencia en JSON; el gráfico usa su posición real.
    audit_figures(report,{k:v for k,v in hist.items() if k!='all'}, charts, selected_areas)
    draw_samples(report,samples,sampled)
    sample_for_review(report,candidates,lookup)
    summary={
        'input_sequences':counts,'complete_pairs':len(entries),'incomplete_files':len(missing),
        'sequences':per_sequence,'normalization':norm_summary,'global_p01_p99_c':[
            x*.04-273.15 for x in bounds], 'raw8_mean_fraction_equal_dn_shift8':float(np.mean([r['raw8_equals_dn_shift8_fraction'] for r in rows])),
        'source_max_dn_fraction':float(hist['all'][np.flatnonzero(hist['all'])[-1]]/hist['all'].sum()),
        'methods':method_summary,'selected':SELECTED,'candidate_frames':len(pairs),
        'empty_masks':sum(r['status']=='mascara_vacia_desconocida' for r in manifest),
        'frames_below_minimum':sum(r['status']=='debajo_area_minima' for r in manifest),
        'candidate_geometry':{k:stats([r[k] for r in candidates]) for k in ('area_fraction','width_fraction','height_fraction')},
        'boxes_flagged_for_review':sum(bool(r['flags']) for r in candidates),
        'flag_counts':dict(Counter(f for row in candidates for f in row['flags'].split('|') if f)),
        'reference_fire_boxes':references,
        'review_sample':'12 propuestas por secuencia, semilla 412. No es anotación independiente.',
    }
    np.savez_compressed(report/'histogramas.npz',**{f'temperature_{k}':v for k,v in hist.items()},
                        **{f'gray_{k}':v for k,v in normalization_hist.items()})
    (report/'resumen.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=SOURCE)
    parser.add_argument('--supplement',type=Path,default=PROJECT/'artifacts/ignite_fuentes')
    parser.add_argument('--report',type=Path,default=PROJECT/'reports/ignite_preparacion')
    parser.add_argument('--output',type=Path,default=PROJECT/'artifacts/ignite_candidate_v1')
    args=parser.parse_args()
    source,supplement,report,derived=(getattr(args,k).resolve() for k in ('root','supplement','report','output'))
    for path in (report,derived):
        if any(path==p or p in path.parents or path in p.parents for p in (source,supplement)):
            parser.error('El informe y los derivados deben quedar fuera de las fuentes')
    if report==derived or report in derived.parents or derived in report.parents:
        parser.error('El informe y el conjunto candidato deben usar destinos independientes')
    run(source,supplement,report,derived)
