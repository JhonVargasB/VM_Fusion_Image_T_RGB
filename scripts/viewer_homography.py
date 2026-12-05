"""Propuestas IR→RGB para el visor con modelos de correspondencias locales."""
import base64
from functools import lru_cache
import importlib.util
from pathlib import Path
import sys
from threading import Lock

import cv2
import numpy as np

LEGACY = Path('/media/jhon/DATOS/Fusion_Imagenes/d/cnn_registration_updated/SuperGluePretrainedNetwork')
WEIGHTS = Path('artifacts/registration/loftr_outdoor.ckpt')
PACKAGES = WEIGHTS.parent/'python'
LOCK = Lock()


@lru_cache(maxsize=2)
def matcher(method):
    import torch
    if method=='loftr':
        if PACKAGES.is_dir() and str(PACKAGES.resolve()) not in sys.path:
            sys.path.insert(0,str(PACKAGES.resolve()))
        if not WEIGHTS.is_file() or not importlib.util.find_spec('kornia'):
            raise ValueError('LoFTR requiere Kornia y el checkpoint LoFTR Outdoor local')
        from kornia.feature import LoFTR
        model = LoFTR(pretrained=None)
        state = torch.load(WEIGHTS, map_location='cpu', weights_only=True)
        model.load_state_dict(state.get('state_dict', state))
        return 'LoFTR + RANSAC', model.eval()
    spec = importlib.util.spec_from_file_location('_local_registration_models', LEGACY/'models/__init__.py',
                                                  submodule_search_locations=[str(LEGACY/'models')])
    if not spec or not (LEGACY/'models/matching.py').is_file():
        raise ValueError('Faltan Kornia y los pesos locales de LoFTR o SuperGlue')
    # Registrar el directorio como paquete, sin copiar el código histórico.
    import types
    package = types.ModuleType(spec.name)
    package.__path__ = [str(LEGACY/'models')]
    sys.modules[spec.name] = package
    from _local_registration_models.matching import Matching
    return 'SuperPoint + SuperGlue + RANSAC', Matching({
        'superpoint': {'max_keypoints': 768},
        'superglue': {'weights': 'outdoor', 'sinkhorn_iterations': 20},
    }).eval()


def propose(rgb_path, ir_path, mono_path, method='homography'):
    import torch
    color = cv2.imread(str(ir_path))
    rgb = cv2.imread(str(rgb_path), cv2.IMREAD_GRAYSCALE)
    mono = cv2.imread(str(mono_path), cv2.IMREAD_GRAYSCALE)
    if rgb is None or mono is None or color is None or mono.shape != rgb.shape or color.shape[:2] != rgb.shape:
        raise ValueError('Se requiere un par con la misma resolución RGB e IR')
    h, w = rgb.shape
    if method=='similarity':
        from src.rgbt_data_audit import estimate
        result=estimate(rgb,mono)
        matrix=np.vstack((result['matrix_ir_to_rgb'],[0,0,1]))
        return preview(color,matrix,'Similitud multimodal',False,0,0)
    # LoFTR necesita conservar detalle fino al relacionar RGB e IR.
    stride = 8 if method=='loftr' else 16
    size = (max(8, round(w/stride)*8), max(8, round(h/stride)*8))
    inputs = [cv2.resize(x,size,interpolation=cv2.INTER_AREA) for x in (mono,rgb)]
    if method=='loftr':
        clahe = cv2.createCLAHE(clipLimit=2, tileGridSize=(8, 8))
        inputs = [clahe.apply(x) for x in inputs]
    with LOCK, torch.inference_mode():
        name,model = matcher(method)
        result = model({f'image{i}':torch.from_numpy(x).float()[None,None]/255 for i,x in enumerate(inputs)})
    if name.startswith('LoFTR'):
        a,b = (result[f'keypoints{i}'].numpy() for i in (0,1))
    else:
        linked = result['matches0'][0].numpy()
        a = result['keypoints0'][0].numpy()[linked>=0]
        b = result['keypoints1'][0].numpy()[linked[linked>=0]]
    extent = [w/size[0],h/size[1]]
    a,b=(np.ascontiguousarray(x*extent,dtype=np.float32) for x in (a,b))
    if len(a)<12:
        raise ValueError(f'{name}: solo {len(a)} correspondencias; no hay candidata fiable')
    matrix,inliers = cv2.findHomography(a,b,cv2.RANSAC,4 if method=='loftr' else 3)
    good = inliers.ravel().astype(bool) if inliers is not None else np.zeros(len(a),bool)
    if matrix is None or not np.isfinite(matrix).all() or good.sum()<4:
        raise ValueError(f'{name}: no se pudo generar una vista previa ({good.sum()}/{len(a)})')
    warped = cv2.warpPerspective(cv2.cvtColor(color,cv2.COLOR_BGR2BGRA),matrix,(w,h))
    coverage=float((warped[:,:,3]>240).mean())
    spread=min(cv2.contourArea(cv2.convexHull(np.ascontiguousarray(points[good]))) for points in (a,b))/(w*h)
    if coverage<.20:
        raise ValueError(f'{name}: la transformación deja casi toda la imagen fuera de la vista')
    eligible=bool(good.sum()>=10 and good.mean()>=.40 and coverage>=.60 and spread>=.06)
    return preview(color,matrix,name,eligible,int(good.sum()),len(a),warped)


def preview(color,matrix,name,eligible,inliers,matches,warped=None):
    h,w=color.shape[:2]
    if warped is None:
        warped=cv2.warpPerspective(cv2.cvtColor(color,cv2.COLOR_BGR2BGRA),matrix,(w,h))
    coverage=float((warped[:,:,3]>240).mean())
    ok, png = cv2.imencode('.png',warped)
    if not ok:
        raise ValueError('No se pudo generar la vista previa')
    return {'algorithm':name,'matrix':matrix.tolist(),'width':w,'height':h,'matches':matches,
            'inliers':inliers,'coverage':coverage,'eligible':eligible,
            'image':'data:image/png;base64,'+base64.b64encode(png).decode()}


def manual_preview(thermal, pairs):
    values=np.asarray(pairs,dtype=float)
    if (values.ndim!=3 or values.shape[1:]!=(2,2) or not 4<=len(values)<=32
        or not np.isfinite(values).all() or ((values<0)|(values>1)).any()):
        raise ValueError('Marca entre 4 y 32 pares de puntos RGB–IR')
    h,w=thermal.shape[:2]
    rgb,ir=(np.ascontiguousarray(values[:,i]*[w,h],dtype=np.float32) for i in (0,1))
    if any(cv2.contourArea(cv2.convexHull(x))<.04*w*h for x in (rgb,ir)):
        raise ValueError('Distribuye los puntos en distintas zonas de la escena')
    matrix,mask=cv2.findHomography(ir,rgb,cv2.RANSAC if len(values)>4 else 0,4)
    count=int(mask.sum()) if mask is not None else 0
    if (matrix is None or count<4 or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12):
        raise ValueError('Los puntos no definen una homografía utilizable')
    result=preview(thermal,matrix,'Homografía con puntos manuales',False,count,len(values))
    if result['coverage']<.20:
        raise ValueError('La transformación deja casi toda la térmica fuera de la vista')
    result['manual_points']=values.tolist()
    return result
