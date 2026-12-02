"""Propagación local de cajas con corte de escena, ida/vuelta y verificación del destino."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np

from src.harmonization_sources import DATA_ROOT, PROJECT_DIR, area, clipped, iou

MAX_GAP = {'flame2_dt':10,'ignite':6}
LK = {'winSize':(21,21),'maxLevel':3}


@dataclass
class SequenceFrame:
    number: int
    path: Path
    native: str


def timeline(root=DATA_ROOT, supplement=PROJECT_DIR/'artifacts/ignite_fuentes'):
    index = defaultdict(dict)
    flame = root/'Datasets/FLAME2-DT/RGB_IR_fuse_labels/images'
    for split in ('train','val'):
        for path in sorted((flame/split).glob('*.jpg')):
            seq,num=path.stem.split('_frame_')
            number=int(num)
            group=index['flame2_dt',seq]
            if number in group:
                raise ValueError(f'Fotograma repetido: {path.stem}')
            group[number]=SequenceFrame(number,path,path.stem)
    base=root/'IGNITE'
    for line in (base/'metadata.jsonl').read_text().splitlines():
        entry=json.loads(line)
        seq,stem=entry['sequence_id'],entry['aligned_id']
        number=int(stem.split('_')[0])
        rel=Path(entry['rgb_file_name'])
        if rel.is_absolute() or '..' in rel.parts or number in index['ignite',seq]:
            raise ValueError(f'Índice IGNITE inválido: {stem}')
        path=base/rel if (base/rel).is_file() else supplement/rel
        index['ignite',seq][number]=SequenceFrame(number,path,f'{seq}_{stem}')
    return index


def read_frame(path):
    rgb = cv2.imread(str(path),cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if rgb is None:
        return None
    width=480
    h,w=rgb.shape[:2]
    gray=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(width,round(width*h/w)),interpolation=cv2.INTER_AREA)
    return gray


def consistent_points(a,b,mask=None,max_corners=180,threshold=1.5):
    points=cv2.goodFeaturesToTrack(a,maxCorners=max_corners,qualityLevel=.012,minDistance=3,mask=mask)
    if points is None:
        return np.empty((0,2)),np.empty((0,2)),0
    moved,g1,_=cv2.calcOpticalFlowPyrLK(a,b,points,None,**LK)
    if moved is None or g1 is None:
        return np.empty((0,2)),np.empty((0,2)),len(points)
    back,g2,_=cv2.calcOpticalFlowPyrLK(b,a,moved,None,**LK)
    if back is None or g2 is None:
        return np.empty((0,2)),np.empty((0,2)),len(points)
    good=(g1.ravel()>0)&(g2.ravel()>0)
    good &= (np.linalg.norm(points[:,0]-back[:,0],axis=1)<=threshold)
    h,w=b.shape
    good &= (moved[:,0,0]>=0)&(moved[:,0,0]<w)&(moved[:,0,1]>=0)&(moved[:,0,1]<h)
    return points[:,0][good],moved[:,0][good],len(points)


def frame_compatible(a,b):
    if a is None or b is None or a.shape!=b.shape:
        return False,'missing_or_changed_frame_geometry'
    old,new,n=consistent_points(a,b)
    if len(old)<max(10,.20*n):
        return False,'low_scene_correspondence'
    motion,inliers=cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=3)
    if motion is None or int(inliers.sum())<max(10,.39*len(old)):
        return False,'scene_cut_or_large_motion'
    h,w=a.shape
    moved=cv2.warpAffine(a,motion,(w,h))
    valid=cv2.warpAffine(np.full_like(a,255),motion,(w,h))>240
    if valid.mean()<.60 or np.median(cv2.absdiff(moved,b)[valid])>34:
        return False,'scene_cut_or_large_motion'
    return True,None


def box_step(a,b,box):
    h,w=a.shape
    x1,y1,x2,y2=(round(val*scale) for val,scale in zip(box,(w,h,w,h)))
    mask=np.zeros_like(a)
    mask[y1:y2,x1:x2]=255
    old,new,n=consistent_points(a,b,mask,max_corners=44,threshold=1.4)
    if len(old)<max(4,.50*n):
        return None,'lost_local_features'
    matrix,inliers=cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=1.8)
    if matrix is None or int(inliers.sum())<max(4,.58*len(old)):
        return None,'local_motion_disagreement'
    scale=float(np.hypot(matrix[0,0],matrix[0,1]))
    if not .76<=scale<=1.32:
        return None,'abrupt_box_scale'
    corners=np.array([[x1,y1],[x1,y2],[x2,y1],[x2,y2]],dtype=float)@matrix[:,:2].T+matrix[:,2]
    result=(corners.min(0).tolist()+corners.max(0).tolist())
    norm=(np.array(result)/[w,h,w,h]).tolist()
    dest=clipped(norm)
    if area(dest)<=.72*area(norm) or not .40<=area(dest)/max(1e-10,area(box))<=2.35:
        return None,'clipped_or_abrupt_box'
    nx,ny,rx,ry=(round(v*s) for v,s in zip(dest,(w,h,w,h)))
    src=a[y1:y2,x1:x2]
    dst=b[ny:ry,nx:rx]
    if min(*src.shape,*dst.shape)<3:
        return None,'tiny_after_tracking'
    s=cv2.resize(src,(20,20),interpolation=cv2.INTER_AREA)
    t=cv2.resize(dst,(20,20),interpolation=cv2.INTER_AREA)
    if min(s.std(),t.std())<3 or float(cv2.matchTemplate(t,s,cv2.TM_CCOEFF_NORMED)[0,0])<.30:
        return None,'appearance_changed'
    return dest,None


def trace(start,frames):
    state=[start]
    for a,b in zip(frames,frames[1:]):
        updated,why=box_step(a,b,state[-1])
        if updated is None:
            return state,why
        if not .32<=area(updated)/area(start)<=3.05:
            return state,'cumulative_box_drift'
        state.append(updated)
    return state,None


def matches(a,b,minimum=.5):
    pairs=sorted(((iou(x['xyxy'],y['xyxy']),i,j)
                  for i,x in enumerate(a) for j,y in enumerate(b) if x['class']==y['class']),reverse=True)
    left,right=set(),set()
    joined=[]
    for q,i,j in pairs:
        if q<minimum:
            break
        if i not in left and j not in right:
            joined.append((i,j,q))
            left.add(i)
            right.add(j)
    return joined,left,right


def tracks_for_interval(left,right,frames):
    left_boxes,right_boxes=left['suggested'],right['suggested']
    candidates=[]
    errors=Counter()
    for i,box in enumerate(left_boxes):
        forward,why=trace(box['xyxy'],frames)
        if why:
            errors[why]+=1
            continue
        returned,why=trace(forward[-1],frames[::-1])
        if why or iou(returned[-1],box['xyxy'])<.55:
            errors['roundtrip_drift']+=1
            continue
        scores=sorted(((iou(forward[-1],target['xyxy']),j) for j,target in enumerate(right_boxes)
                       if target['class']==box['class']),reverse=True)
        if not scores or scores[0][0]<.50:
            errors['no_corrob_at_destination']+=1
            continue
        if len(scores)>1 and scores[0][0]-scores[1][0]<.12:
            errors['competing_identities']+=1
            continue
        q,j=scores[0]
        backwards,why=trace(right_boxes[j]['xyxy'],frames[::-1])
        if why or iou(backwards[-1],box['xyxy'])<.50:
            errors['destination_backtrack_failed']+=1
            continue
        candidates.append((i,j,q,forward,iou(returned[-1],box['xyxy'])))
    tracks=[]
    targets=Counter(j for _,j,*_ in candidates)
    left_seen,right_seen=set(),set()
    for i,j,q,trajectory,roundtrip in candidates:
        if targets[j]!=1:
            errors['competing_identities']+=1
            continue
        a,b=left_boxes[i],right_boxes[j]
        tracks.append({'class':a['class'],'left_proposal':a['id'],'right_proposal':b['id'],
                       'xyxy_by_frame':trajectory,'destination_iou':q,'roundtrip_iou':roundtrip})
        left_seen.add(i)
        right_seen.add(j)
    return tracks,dict(errors),{'possible_appearances':len(right_boxes)-len(right_seen),
                                'possible_disappearances_or_lost_tracks':len(left_boxes)-len(left_seen)}


def propagate(items,index):
    sequences = defaultdict(list)
    for item in items:
        if item['dataset'] in MAX_GAP:
            sequences[item['dataset'],item['sequence']].append(item)
    intervals=[]
    for (domain,sequence),rows in sorted(sequences.items()):
        raw=index[domain,sequence]
        rows.sort(key=lambda i:i['frame'])
        rows[0]['keyframe']=True
        for left,right in zip(rows,rows[1:]):
            n,m=left['frame'],right['frame']
            if m<=n or raw[n].native!=left['stem'] or raw[m].native!=right['stem']:
                raise ValueError(f'Orden ambiguo entre {left["id"]} y {right["id"]}')
            info={'id':f'{domain}_{sequence}_{n}_{m}','dataset':domain,'sequence':sequence,
                  'left':left['id'],'right':right['id'],'distance':m-n,'tracks':[]}
            intervals.append(info)
            if m-n>MAX_GAP[domain]:
                info['status']='gap'
                right['keyframe']=True
                continue
            if any(k not in raw for k in range(n,m+1)):
                info['status']='frame_missing'
                right['keyframe']=True
                continue
            frames=[read_frame(raw[k].path) for k in range(n,m+1)]
            reason=None
            for previous,current in zip(frames,frames[1:]):
                compatible,reason=frame_compatible(previous,current)
                if not compatible:
                    break
            if reason:
                info['status']='interrupted_scene'
                info['stop_reason']=reason
                right['keyframe']=True
                continue
            tracks,errors,change=tracks_for_interval(left,right,frames)
            info.update(status='tracked' if tracks else 'no_corroborated_track',tracks=tracks,errors=errors,**change)
            if errors or change['possible_appearances'] or not tracks:
                right['keyframe']=True
            if tracks:
                info['context']=[str(raw[k].path) for k in range(n,m+1)]
    return intervals
