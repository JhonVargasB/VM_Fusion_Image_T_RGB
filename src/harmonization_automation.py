"""Propuestas, acuerdos y diferencias sin promover cajas a etiquetas verificadas."""

from collections import Counter
from itertools import combinations

import cv2
import numpy as np
from PIL import Image

from scripts.prepare_ignite import methods, registration
from src.harmonization_sources import area, bbox, clipped, iou, overlap
from src.harmonization_temporal import matches

CLASSES = ('smoke','fire','person')
HIGH = .55
MID = .35
RISK_LABELS = {
    'model_conflict':'Contradicción entre modelos',
    'temporal_inconsistent':'Inconsistencia temporal',
    'semantic_ambiguity':'Ambigüedad semántica',
    'alignment_issue':'Problema de alineamiento RGB–T',
    'alignment_unknown':'Registro RGB–T sin estimar',
    'original_difference':'Diferencia con anotación original',
    'geometry_issue':'Incidencia geométrica',
    'no_proposal':'Sin propuesta, ausencia desconocida',
}
RISK_WEIGHTS = dict(zip(RISK_LABELS,(5,5,4,6,2,2,2,2)))


def originals(item):
    return [b for group in item['originals'].values() for b in group if b['id'] in item['primary_ids']]


def source_boxes(item):
    output,seen,findings=[],set(),Counter()
    for group in item['originals'].values():
        for row in group:
            primary=row['id'] in item['primary_ids']
            if not primary and row['sensor']!='ir':
                continue
            corners=bbox(row)
            fixed=clipped(corners)
            key=(row['sensor'],row['class'],*fixed)
            duplicates=key in seen
            seen.add(key)
            if not area(fixed) or duplicates:
                findings['duplicate' if duplicates else 'degenerate']+=1
                status='rechazada'
            else:
                status='requiere_revision' if primary else 'ambigua'
            extension=max(abs(a-b) for a,b in zip(corners,fixed))
            if extension>1e-8:
                findings['clipped_for_proposal']+=1
                if extension*max(item['width'],item['height'])>.5:
                    findings['material_out_of_bounds']+=1
            output.append({'id':'base:'+row['id'],'class':row['class'] if primary else 'hot_region',
                           'xyxy':fixed,'sources':[row['id']],'confidence':None,
                           'method':'original_rgb' if primary else 'original_ir','status':status})
    return output,dict(findings)


def fire_component_map(rgb):
    h,s,v=cv2.split(cv2.cvtColor(rgb,cv2.COLOR_BGR2HSV))
    plausible=((h<=35)|(h>=171))&(s>=96)&(v>=170)
    return cv2.connectedComponentsWithStats(plausible.astype(np.uint8),connectivity=8)


def crop_indexes(rect,shape):
    h,w=shape
    x1,y1,x2,y2=(int(round(a*b)) for a,b in zip(rect,(w,h,w,h)))
    return slice(y1,y2),slice(x1,x2)


def components_near(box,labels,stats):
    patch=labels[crop_indexes(box,labels.shape)]
    if not patch.size:
        return set()
    counts=Counter(int(x) for x in patch.ravel())
    return {idx for idx,n in counts.items() if idx and n>=max(6,.025*patch.size)
            and stats[idx,cv2.CC_STAT_AREA]>=8}


def enclosed(a,b):
    intersection,_=overlap(a,b)
    return intersection/max(area(a),1e-10)


def revise_fire(rgb,original,detected):
    """La continuidad de color visible y una predicción RGB respaldan sugerencias de instancia."""
    proposals=[]
    if not original or not detected:
        return proposals
    _,labels,stats,_=fire_component_map(rgb)
    support={row['id']:components_near(row['xyxy'],labels,stats) for row in [*original,*detected]}
    for prediction in detected:
        if prediction['confidence']<MID or not support[prediction['id']]:
            continue
        contained=[row for row in original if enclosed(row['xyxy'],prediction['xyxy'])>=.58 and
                   support[row['id']] & support[prediction['id']]]
        for left,right in combinations(contained,2):
            shared=support[left['id']] & support[right['id']] & support[prediction['id']]
            if iou(left['xyxy'],right['xyxy'])>.60 or not shared:
                continue
            a,b=left['xyxy'],right['xyxy']
            joined=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
            if enclosed(joined,prediction['xyxy'])<.58:
                continue
            proposals.append({'class':'fire','xyxy':joined,'sources':[*left['sources'],*right['sources'],prediction['id']],
                              'kind':'merge','evidence':'visible_component_and_rgb_detector'})
            break
    for raw in original:
        inside=[r for r in detected if r['confidence']>=MID and
                enclosed(r['xyxy'],raw['xyxy'])>=.72 and support[r['id']]]
        for left,right in combinations(inside,2):
            if iou(left['xyxy'],right['xyxy'])>.22 or support[left['id']] & support[right['id']]:
                continue
            for prediction in (left,right):
                proposals.append({'class':'fire','xyxy':prediction['xyxy'],
                                  'sources':[*raw['sources'],prediction['id']],
                                  'kind':'split','evidence':'separate_visible_components_and_rgb_detections'})
            break
    return proposals


def thermal_cues(item,rgb,fire):
    thermal_path=item['paths']['thermal']
    if not thermal_path:
        return [],{},None
    if item['dataset']=='ignite':
        with Image.open(item['paths']['mask']) as photo:
            mask=np.asarray(photo)>0
        if int(mask.sum())!=item['cues']['hot_pixels']:
            raise ValueError(f'Cambió la máscara de {item["id"]}')
        variants=methods(mask) if mask.any() else {'raw_min16':[],'close5_min16':[]}
        modified=[]
        for n,(x1,y1,x2,y2,_) in enumerate(variants['close5_min16'],1):
            h,w=mask.shape
            rect=[x1/w,y1/h,x2/w,y2/h]
            supported=any(p['confidence']>=MID and enclosed(rect,p['xyxy'])>=.50 for p in fire)
            modified.append({'id':f'hot:{n}','class':'hot_region','xyxy':rect,'sources':[],
                             'method':'mask80_close5_min16','confidence':None,'status':'ambigua',
                             'rgb_fire_support':supported})
        morphology={'raw_min16':len(variants['raw_min16']),'close5_min16':len(modified),'mask_empty':not mask.any(),
                    'without_rgb_fire_support':sum(not p['rgb_fire_support'] for p in modified)}
    else:
        mask=np.zeros(rgb.shape[:2],dtype=bool)
        modified,morphology=[],{}
    thermal=cv2.imread(thermal_path,cv2.IMREAD_GRAYSCALE)
    if thermal is None or thermal.shape!=mask.shape:
        raise ValueError(f'Cuarto canal incompatible: {item["id"]}')
    estimate=registration(rgb,thermal,mask)
    return modified,morphology,estimate


def decorate_direct(outputs):
    proposals={}
    for name,boxes in outputs.items():
        proposals[name]=[{
            **b,'id':f'{name}:{i}', 'sources':[],
            'status':'alta_confianza' if b['confidence']>=HIGH else 'confianza_intermedia' if b['confidence']>=MID else 'baja_confianza',
        } for i,b in enumerate(boxes,1)]
    return proposals


def assemble(item,rgb,raw):
    base,fixes=source_boxes(item)
    direct=decorate_direct(raw)
    rgb_orig=[p for p in base if p['method']=='original_rgb' and p['status']!='rechazada']
    orig_for_class={cls:[p for p in rgb_orig if p['class']==cls] for cls in CLASSES}
    fires=[p for p in direct['r3e6'] if p['class']=='fire']
    smoke_a=[p for p in direct['r3e6'] if p['class']=='smoke']
    smoke_b=direct['v6a']
    smoke_links,used_a,used_b=matches(smoke_a,smoke_b)
    generated=[]
    consensus=[]
    for i,j,similarity in smoke_links:
        a,b=smoke_a[i],smoke_b[j]
        merged=np.mean((a['xyxy'],b['xyxy']),axis=0).tolist()
        consensus.append({'id':f'smoke_agreement:{len(consensus)+1}','class':'smoke','xyxy':merged,
                          'sources':[a['id'],b['id']],'method':'smoke_consensus',
                          'model_iou':round(similarity,4),'confidence':min(a['confidence'],b['confidence']),
                          'status':'alta_confianza' if similarity>=.60 and min(a['confidence'],b['confidence'])>=MID
                          else 'confianza_intermedia'})
    for candidate in consensus:
        references=orig_for_class['smoke']
        same=[p for p in references if iou(p['xyxy'],candidate['xyxy'])>=.35]
        if same and max(iou(p['xyxy'],candidate['xyxy']) for p in same)<.80:
            generated.append({'class':'smoke','xyxy':candidate['xyxy'],
                              'sources':candidate['sources']+[best['sources'][0]
                                    for best in sorted(same,key=lambda r: -iou(r['xyxy'],candidate['xyxy']))[:1]],
                              'kind':'boundary','evidence':'two_smoke_detectors_and_original'})
    generated+=revise_fire(rgb,orig_for_class['fire'],fires)
    for i,b in enumerate(generated,1):
        b.update(id=f'edit:{i}',method=b['kind']+'_suggestion',status='requiere_revision',confidence=None)
    anchors=[
        *fires,*direct['person'],*consensus,
        *(p for i,p in enumerate(smoke_a) if i not in used_a),
        *(p for j,p in enumerate(smoke_b) if j not in used_b),
    ]
    # Evitar dos anclas de humo incompatibles sobre el mismo contorno. El desacuerdo se conserva en propuestas.
    suggested=[]
    for b in sorted(anchors,key=lambda p:(p['method']!='smoke_consensus',-p['confidence'])):
        if b['confidence']<(.22 if b['class']=='person' else MID) or any(
            p['class']==b['class'] and iou(p['xyxy'],b['xyxy'])>=.38 for p in suggested
        ):
            continue
        suggested.append(b)
    # Un borrador inicial conserva la geometría de las cajas RGB y agrega propuestas sin pareja.
    # Los desacuerdos de borde se muestran por separado para que el revisor decida.
    _,_,already_represented=matches(rgb_orig,suggested)
    draft=rgb_orig+[p for j,p in enumerate(suggested) if j not in already_represented]
    thermal,morph,reg=thermal_cues(item,rgb,fires)
    if item['dataset']=='ignite':
        base=[b for b in base if b['method']!='original_ir']
    for hint in base:
        if hint['class']=='hot_region' and hint['status']!='rechazada':
            hint['rgb_fire_support']=any(enclosed(hint['xyxy'],p['xyxy'])>=.50 and p['confidence']>=MID for p in fires)
    differences={}
    for cls in CLASSES:
        existing=orig_for_class[cls]
        new=[p for p in suggested if p['class']==cls]
        joined,_,_=matches(existing,new)
        existing_covers_class=item['dataset']!='ignite' and cls!='person'
        differences[cls]={'original':len(existing) if existing_covers_class else None,
                          'suggested':len(new),'matched_iou05':len(joined) if existing_covers_class else None,
                          'original_unmatched':len(existing)-len(joined) if existing_covers_class else None,
                          'suggestions_unmatched':len(new)-len(joined) if existing_covers_class else None}
    flags=[]
    if any(p['confidence']>=MID for i,p in enumerate(smoke_a) if i not in used_a) or any(
            p['confidence']>=MID for i,p in enumerate(smoke_b) if i not in used_b):
        flags.append('model_conflict')
    if any(p['class']=='hot_region' and not p.get('rgb_fire_support') and p['status']=='ambigua' for p in [*base,*thermal]):
        flags.append('semantic_ambiguity')
    if reg is not None:
        delta=reg['registration_px']
        if delta is None:
            flags.append('alignment_unknown')
        elif delta>8:
            flags.append('alignment_issue')
    if any(x['original_unmatched'] or x['suggestions_unmatched'] for x in differences.values()):
        flags.append('original_difference')
    if any(fixes.get(k) for k in ('duplicate','degenerate','material_out_of_bounds')):
        flags.append('geometry_issue')
    if not suggested:
        flags.append('no_proposal')
    confidence='baja_confianza'
    if any(p['status']=='alta_confianza' for p in suggested):
        confidence='alta_confianza'
    elif suggested:
        confidence='confianza_intermedia'
    return {**item,'proposals':base+sum(direct.values(),[])+thermal+consensus+generated,'suggested':suggested,'combined_draft':draft,
            'comparison':{'smoke_matches':[round(link[2],4) for link in smoke_links],
                          'smoke_r3e6':len(smoke_a),'smoke_v6a':len(smoke_b),'diff':differences,
                          'alignment':reg,'morphology':morph,'geometry_changes':fixes,'edits':Counter(p['kind'] for p in generated)},
            'auto_review':{'confidence':confidence,'flags':flags},'keyframe':False,'temporal_groups':[]}


def prioritize(item):
    review=item['auto_review']
    review['priority']=sum(RISK_WEIGHTS[k] for k in review['flags'])+(review['confidence']=='baja_confianza')+item['keyframe']
    review['first_pass']=('alignment_issue' in review['flags'] or 'model_conflict' in review['flags']
                          or 'temporal_inconsistent' in review['flags'] or review['confidence']=='baja_confianza'
                          or 'geometry_issue' in review['flags'])
    return review['priority']
