"""Compara las anotaciones originales de detección de RGBT-3M, FLAME2-DT y D-Fire."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


ROOT = Path('/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset')
OUTPUT = Path(__file__).resolve().parents[1] / 'reports/comparacion_anotaciones'
VISIBLE_CLASSES = {0: 'humo', 1: 'fuego'}
FLAME_CLASSES = {0: 'fuego', 1: 'humo'}
COLORS = {'fuego': '#ff912f', 'humo': '#35e6ed', 'persona': '#b6ff69'}
IOU_LIMITS = (0.1, 0.5, 0.8, 0.95)


@dataclass
class Frame:
    split: str
    label: Path
    image: Path
    size: tuple
    boxes: list

    def geometry(self):
        if not self.boxes:
            return np.empty((0, 4))
        xywh = np.array([box[2] for box in self.boxes])
        half_size = xywh[:, 2:] / 2
        return np.column_stack((xywh[:, :2] - half_size, xywh[:, :2] + half_size))


def files(folder, suffix):
    return {p.stem: p for p in folder.glob(f'*{suffix}') if p.stem != 'classes'}


def collect(variant, batch, classes, inventory, issues):
    frames = {}
    for split, images_folder, labels_folder in batch:
        images = files(images_folder, '.jpg')
        labels = files(labels_folder, '.txt')
        widths = Counter()
        class_ids = Counter()
        tokens = Counter()
        orientations = Counter()
        unusual_orientation = {}
        bounds = np.array([[np.inf] * 4, [-np.inf] * 4])
        for stem, image in sorted(images.items()):
            with Image.open(image) as source:
                width, height = source.size
                widths[f'{width}x{height}'] += 1
                orientation = source.getexif().get(274)
                orientations[str(orientation)] += 1
                if orientation not in (None, 1):
                    unusual_orientation[stem] = orientation
            if stem not in labels:
                continue
            path = labels[stem]
            records = []
            for line_no, line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(), 1):
                if not line.strip():
                    continue
                fields = line.split()
                tokens[len(fields)] += 1
                try:
                    cid = int(fields[0])
                    x, y, w, h = values = tuple(map(float, fields[1:]))
                    if not all(map(math.isfinite, values)):
                        raise ValueError('nonfinite')
                except ValueError:
                    issues.append((variant, split, stem, line_no, '', 'formato', ''))
                    continue
                class_ids[cid] += 1
                if cid not in classes:
                    issues.append((variant, split, stem, line_no, cid, 'id_desconocido', ''))
                    continue
                records.append((line_no, classes[cid], values))
                bounds[0] = np.minimum(bounds[0], values)
                bounds[1] = np.maximum(bounds[1], values)
                if any(value < 0 or value > 1 for value in values):
                    issues.append((variant, split, stem, line_no, cid, 'valor_fuera_de_0_a_1', ''))
                if w <= 0 or h <= 0:
                    issues.append((variant, split, stem, line_no, cid, 'area_no_positiva', ''))
                excess = max(0, (w/2-x)*width, (x+w/2-1)*width,
                             (h/2-y)*height, (y+h/2-1)*height)
                if excess > 1e-7:
                    issues.append((variant, split, stem, line_no, cid, 'esquina_fuera', round(excess, 8)))
            if stem in frames:
                raise ValueError(f'Fotograma repetido en {variant}: {stem}')
            frames[stem] = Frame(split, path, image, (width, height), records)
        metadata = labels_folder/'classes.txt'
        inventory.append({
            'variant': variant, 'split': split, 'images': len(images), 'labels': len(labels),
            'unpaired_images': sorted(images.keys() - labels.keys()),
            'unpaired_labels': sorted(labels.keys() - images.keys()),
            'resolutions': dict(sorted(widths.items())), 'column_count': dict(tokens),
            'raw_class_ids': dict(class_ids),
            'raw_xywh_min_max': bounds.tolist() if np.isfinite(bounds).all() else None,
            'exif_orientation_counts': dict(orientations),
            'nonstandard_exif_orientation': unusual_orientation,
            'local_classes_txt': metadata.read_text().splitlines() if metadata.exists() else None,
        })
    return frames


def box_overlaps(first, second):
    first = np.clip(first, 0, 1)
    second = np.clip(second, 0, 1)
    w_h = np.maximum(0, np.minimum(first[:, None, 2:], second[None, :, 2:]) -
                     np.maximum(first[:, None, :2], second[None, :, :2]))
    inter = np.prod(w_h, axis=2)
    first_areas = np.prod(np.maximum(0, first[:, 2:] - first[:, :2]), axis=1)
    second_areas = np.prod(np.maximum(0, second[:, 2:] - second[:, :2]), axis=1)
    union = first_areas[:, None] + second_areas[None, :] - inter
    smallest = np.minimum(first_areas[:, None], second_areas[None, :])
    iou = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    containment = np.divide(inter, smallest, out=np.zeros_like(inter), where=smallest > 0)
    return iou, containment


def distribution(values):
    a = np.asarray(values)
    return {f'p{p:02d}': float(v) for p, v in zip((0, 10, 25, 50, 75, 90, 99, 100),
                                                np.percentile(a, (0, 10, 25, 50, 75, 90, 99, 100)))}


def measurements(variant, frames, image_rows, overlap_rows):
    sizes, overlap_stats, counts = defaultdict(list), defaultdict(Counter), defaultdict(list)
    for stem, frame in frames.items():
        size_x, size_y = frame.size
        original = Counter((name, xywh) for _, name, xywh in frame.boxes)
        classes = Counter(name for _, name, _ in frame.boxes)
        valid = Counter()
        geometry = frame.geometry()
        clipped = np.clip(geometry, 0, 1)
        for (_, name, _), (x1, y1, x2, y2) in zip(frame.boxes, clipped):
            w, h = x2-x1, y2-y1
            if w > 0 and h > 0:
                valid[name] += 1
                sizes[name].append((w, h, w*h, w*size_x, h*size_y, w*h*size_x*size_y))
        image_rows.append((variant, frame.split, stem, size_x, size_y, len(frame.boxes),
                           classes['fuego'], classes['humo'], classes['persona'], sum(valid.values())))
        for name in COLORS:
            counts[name].append(classes[name])
        counts['total'].append(len(frame.boxes))
        for (name, _), n in original.items():
            overlap_stats[(name,name)]['exact_duplicate_extra_rows'] += n-1
        if len(clipped) < 2:
            continue
        iou, containment = box_overlaps(geometry, geometry)
        a, b = np.triu_indices(len(frame.boxes), k=1)
        positive = (iou[a, b] > 0)
        pairs_in_frame = defaultdict(set)
        for i, j in zip(a[positive], b[positive]):
            first, second = frame.boxes[i], frame.boxes[j]
            key = tuple(sorted((first[1], second[1])))
            stat = overlap_stats[key]
            score, cover = iou[i, j], containment[i, j]
            stat['intersection_positive'] += 1
            pairs_in_frame[key].add('intersection_positive')
            for limit in IOU_LIMITS:
                if score >= limit:
                    stat[f'iou_ge_{limit:g}'] += 1
                    pairs_in_frame[key].add(f'iou_ge_{limit:g}')
            if cover >= 0.9:
                stat['intersection_over_smaller_ge_0.9'] += 1
                pairs_in_frame[key].add('intersection_over_smaller_ge_0.9')
            if score >= 0.8 or cover >= 0.9:
                overlap_rows.append((variant, frame.split, stem, first[0], first[1], second[0], second[1],
                                     round(float(score), 6), round(float(cover), 6), first[1:] == second[1:]))
        for key, seen in pairs_in_frame.items():
            for metric in seen:
                overlap_stats[key][metric+'_frames'] += 1
    quantity = {
        name: {'rows': sum(v), 'frames_with_class': sum(n > 0 for n in v), 'mean_per_frame': float(np.mean(v)),
               'mean_when_present': float(np.mean([n for n in v if n])) if any(v) else None,
               'counts_histogram': dict(sorted(Counter(v).items())), 'percentiles': distribution(v)}
        for name, v in counts.items()
    }
    stats_by_size = {}
    for name, values in sizes.items():
        a = np.array(values)
        stats_by_size[name] = {key: distribution(a[:, index])
                               for index, key in enumerate(('width_fraction', 'height_fraction', 'area_fraction',
                                                           'width_px', 'height_px', 'area_px2'))}
        stats_by_size[name]['valid_boxes'] = len(a)
        stats_by_size[name]['area_fraction_thresholds'] = {
            f'area_lt_{limit:g}': float(np.mean(a[:, 2] < limit)) for limit in (0.001, 0.01, 0.05, 0.12)
        }
    return {'frames': len(frames), 'counts': quantity, 'geometry': stats_by_size,
            'overlap': {'/'.join(key): dict(stat) for key, stat in sorted(overlap_stats.items())}}, sizes


def labelled_multiset(frame):
    return Counter((name, geom) for _, name, geom in frame.boxes)


def cross_reference(rgb_frames, ir_frames, other_frames, prefix):
    evidence, pair_rows = Counter(), []
    for stem in sorted(rgb_frames.keys() & ir_frames.keys()):
        rgb, ir = rgb_frames[stem], ir_frames[stem]
        a, b = labelled_multiset(rgb), labelled_multiset(ir)
        evidence['paired_frames'] += 1
        evidence['same_resolution'] += rgb.size == ir.size
        if prefix == 'FLAME2-DT':
            evidence['fused_equals_rgb_plus_ir'] += labelled_multiset(other_frames[stem]) == a+b
        else:
            evidence['ir_equals_visible_without_smoke'] += Counter({k:v for k,v in a.items() if k[0]!='humo'}) == b
        if prefix != 'FLAME2-DT':
            continue
        first_class = np.array([name=='fuego' for _, name, _ in rgb.boxes], dtype=bool)
        second_class = np.array([name=='fuego' for _, name, _ in ir.boxes], dtype=bool)
        rgb_fire = [box for box in rgb.boxes if box[1]=='fuego']
        ir_fire = [box for box in ir.boxes if box[1]=='fuego']
        iou, cover = box_overlaps(rgb.geometry()[first_class], ir.geometry()[second_class])
        evidence['rgb_fire_rows'] += len(rgb_fire)
        evidence['ir_fire_rows'] += len(ir_fire)
        best = {}
        for name, matrix in [('iou', iou), ('coverage', cover)]:
            for j, mode in enumerate(('rgb','ir')):
                result = matrix if j==0 else matrix.T
                best[name,mode] = result.max(axis=1, initial=0)
                for limit in (0.1, 0.5, 0.8, 0.9):
                    evidence[f'{mode}_fire_has_{name}_ge_{limit:g}'] += int(np.count_nonzero(best[name,mode] >= limit))
        for j,(line,_,_) in enumerate(rgb_fire):
            counterpart = ir_fire[iou[j].argmax()][0] if iou.shape[1] and best['iou','rgb'][j]>0 else ''
            pair_rows.append((stem, line, counterpart, round(float(best['iou','rgb'][j]),6),
                              round(float(best['coverage','rgb'][j]),6)))
    return dict(evidence), pair_rows


def save_csv(path, headings, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(headings)
        writer.writerows(rows)


def charts(output, all_sizes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    focus = ('RGBT-3M/all','FLAME2-DT/RGB','FLAME2-DT/IR','D-Fire/RGB')
    metrics = ('Ancho / ancho de imagen', 'Alto / alto de imagen', 'Área / área de imagen')
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout='constrained')
    for row, name in enumerate(('fuego', 'humo')):
        for col, metric in enumerate(metrics):
            ax = axs[row,col]
            for variant in focus:
                if name in all_sizes[variant]:
                    values = np.sort(np.asarray(all_sizes[variant][name])[:, col])
                    ax.plot(values*100, np.arange(1,len(values)+1)/len(values), label=variant)
            ax.set(xscale='log', xlabel=metric+' (%)', ylabel='Proporción acumulada', title=name.capitalize())
            ax.grid(alpha=0.25, which='both')
    axs[0,0].legend(loc='upper left', fontsize=8)
    fig.suptitle('Distribución acumulada de cajas válidas en el marco de cada imagen')
    fig.savefig(output/'distribuciones.png', dpi=165)
    plt.close(fig)


def draw_comparison(folder, name, panels):
    thumb_size = (480, 360)
    ncols = len(panels)
    canvas = Image.new('RGB', (thumb_size[0]*ncols, thumb_size[1]+83), '#1b222e')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype('DejaVuSans.ttf', 16)
    small = ImageFont.truetype('DejaVuSans.ttf', 13)
    for index, (frame, label, title) in enumerate(panels):
        with Image.open(frame.image) as src:
            rendered = ImageOps.contain(src.convert('RGB'), thumb_size)
        box_draw = ImageDraw.Draw(rendered)
        w,h = rendered.size
        for (_, cls, _), (x1,y1,x2,y2) in zip(label.boxes, np.clip(label.geometry(),0,1)):
            if x2>x1 and y2>y1:
                box_draw.rectangle((x1*w,y1*h,min(w-1,x2*w),min(h-1,y2*h)), outline=COLORS[cls], width=2)
        x = index*thumb_size[0]
        canvas.paste(rendered,(x+(thumb_size[0]-w)//2,35))
        draw.text((x+8,7),title,font=font,fill='white')
        draw.text((x+8,thumb_size[1]+39),f'{frame.image.name}  ·  {frame.size[0]}×{frame.size[1]}',
                  font=small,fill='white')
    for index, (label, color) in enumerate(COLORS.items()):
        x = 8 + index * 105
        draw.rectangle((x, thumb_size[1]+62, x+12, thumb_size[1]+72), outline=color, width=2)
        draw.text((x+17,thumb_size[1]+58),label.capitalize(),font=small,fill='white')
    canvas.save(folder/f'{name}.jpg', quality=93)


def illustrations(output, variants):
    folder = output/'ejemplos'
    folder.mkdir(exist_ok=True)
    rgbt, rgbt_ir = (variants[f'RGBT-3M/{v}'] for v in ('all','no_smoke'))
    frgb, fir, fused = (variants[f'FLAME2-DT/{v}'] for v in ('RGB','IR','fuse'))
    dfire = variants['D-Fire/RGB']
    flame_examples = ('7_frame_0106','6_frame_0186','3_frame_0145','4_frame_0152','5_frame_0144')
    for stem in flame_examples:
        draw_comparison(folder, f'FLAME_{stem}', [(frgb[stem],frgb[stem],'RGB + sus etiquetas'),
                         (fir[stem],fir[stem],'Térmica + sus etiquetas'),
                         (fused[stem],fused[stem],'RGB + etiquetas fusionadas')])
    for video in (1,2,3,4,5,8,10):
        subset = [(stem,frame) for stem,frame in rgbt.items() if stem.startswith(f'video{video}_')]
        eligible = [(stem,frame) for stem,frame in subset if len({b[1] for b in frame.boxes})==3]
        work = eligible or subset
        stem, frame = work[len(work)//2]
        draw_comparison(folder, f'RGBT_{stem}', [(frame,frame,'RGB + labels_all'),
                         (rgbt_ir[stem],rgbt_ir[stem],'Térmica + labels_no_smoke')])
    for kind, stems in [
        ('llamas_humo_personas', ('AoF04009','WEB01945','WEB01946')),
        ('fuego_visible_camara_fija', ('AoF00001','PublicDataset00003','AoF00002')),
        ('negativos', ('AoF00000','PublicDataset00861','WEB00000')),
        ('bordes_irregulares', ('WEB09363','WEB05362','WEB05162')),
    ]:
        draw_comparison(folder, f'DFire_{kind}', [(dfire[s],dfire[s],f'D-Fire | {dfire[s].split}') for s in stems])
    anchor = next(f for f in rgbt.values() if f.image.name.startswith('video3_') and
                  {'fuego','humo'} <= {b[1] for b in f.boxes})
    draw_comparison(folder,'comparacion_rgb',[(anchor,anchor,'RGBT-3M | visible'),
                    (frgb['7_frame_0106'],frgb['7_frame_0106'],'FLAME2-DT | visible'),
                    (dfire['WEB01945'],dfire['WEB01945'],'D-Fire | visible')])


def run(root, output):
    output.mkdir(parents=True, exist_ok=True)
    rgbt = root/'RGBT-3M'
    flame = root/'Datasets/FLAME2-DT'
    fuse = flame/'RGB_IR_fuse_labels'
    dfire = root/'D-Fire'
    main_splits = ('train','test')
    specs = {
        'RGBT-3M/all': ({**VISIBLE_CLASSES,2:'persona'}, [(s,rgbt/'rgb'/s,rgbt/'labels_all'/s) for s in main_splits]),
        'RGBT-3M/no_smoke': ({0:'fuego',1:'persona'}, [(s,rgbt/'ir'/s,rgbt/'labels_no_smoke'/s) for s in main_splits]),
        'FLAME2-DT/RGB': (FLAME_CLASSES, [('all',flame/'RGB+RGB_labels/RGB/images',flame/'RGB+RGB_labels/RGB/labels')]),
        'FLAME2-DT/IR': ({0:'fuego'}, [('all',flame/'IR/images',flame/'IR/labels')]),
        'FLAME2-DT/fuse': (FLAME_CLASSES, [(s,fuse/'images'/s,fuse/'labels'/s) for s in ('train','val')]),
        'D-Fire/RGB': (VISIBLE_CLASSES, [(s,dfire/s/'images',dfire/s/'labels') for s in main_splits]),
    }
    inventory, issues, image_rows, overlap_rows = [], [], [], []
    variants, datasets, all_sizes = {}, {}, {}
    for name,(classes,batch) in specs.items():
        frames = collect(name,batch,classes,inventory,issues)
        print(f'{name}: {len(frames)} fotogramas',flush=True)
        variants[name] = frames
        datasets[name], all_sizes[name] = measurements(name,frames,image_rows,overlap_rows)
        datasets[name]['map'] = classes
    rgbt_reference,_ = cross_reference(variants['RGBT-3M/all'],variants['RGBT-3M/no_smoke'],None,'RGBT-3M')
    flame_reference,pairs = cross_reference(variants['FLAME2-DT/RGB'],variants['FLAME2-DT/IR'],
                                             variants['FLAME2-DT/fuse'],'FLAME2-DT')
    save_csv(output/'cajas_invalidas.csv',('variante','split','imagen','linea','id','hallazgo','exceso_max_px'),issues)
    save_csv(output/'objetos_por_fotograma.csv',('variante','split','imagen','ancho','alto','total','fuego','humo',
                                              'persona','validas_con_recorte_virtual'),image_rows)
    save_csv(output/'solapamientos.csv',('variante','split','imagen','linea_1','clase_1','linea_2','clase_2','IoU',
                                         'interseccion_sobre_menor','exacta'),overlap_rows)
    save_csv(output/'flame_cruce_rgb_ir.csv',('imagen','linea_rgb','linea_ir_mejor_iou','mejor_iou',
                                             'max_interseccion_sobre_menor'),pairs)
    (output/'resumen.json').write_text(json.dumps({
        'inventory':inventory,'variants':datasets,'rgbt_reference':rgbt_reference,'flame_reference':flame_reference,
        'scope':{'original_split_names':True,'video9_used':False,'geometry_virtual_clipped':True,
                 'repeated_rows_counted_in_distributions':True,'edge_detection_tolerance_px':1e-7},
    },indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    charts(output,all_sizes)
    illustrations(output,variants)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--output',type=Path,default=OUTPUT)
    args = parser.parse_args()
    root, output = args.root.resolve(), args.output.resolve()
    if root == output or root in output.parents or output in root.parents:
        parser.error('El destino debe estar fuera de los originales')
    run(root, output)
