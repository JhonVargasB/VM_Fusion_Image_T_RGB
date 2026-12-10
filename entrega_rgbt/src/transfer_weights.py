"""Transferencia explícita entre entradas y espacios de clases de YOLO11n."""

from copy import deepcopy

import torch

from src.models.yolo11n import new_yolo11n


def transfer_yolo11n(cfg, channels, names, pretrained, verbose=True):
    if pretrained is None or pretrained.yaml.get('scale') != 'n':
        raise ValueError('Se requieren pesos locales de YOLO11n')
    model = new_yolo11n(deepcopy(cfg),channels,len(names),verbose)
    if any(pretrained.yaml.get(key)!=model.yaml[key] for key in ('backbone','head')):
        raise ValueError('El checkpoint de origen no usa el mismo grafo YOLO11n')
    model.names = names
    src, dst = pretrained.state_dict(), model.state_dict()
    source_names = dict(enumerate(pretrained.names)) if isinstance(pretrained.names,list) else pretrained.names
    source_by_name = {name:int(cid) for cid,name in source_names.items()}
    mapped = {name:(source_by_name[name],cid) for cid,name in names.items() if name in source_by_name}
    stem = 'model.0.conv.weight'
    source_ch = src[stem].shape[1]
    if (source_ch,channels) not in ((3,3),(3,4),(4,4)):
        raise ValueError(f'Transición no admitida: {source_ch} → {channels}')
    if src[stem].shape[0]!=dst[stem].shape[0] or src[stem].shape[2:]!=dst[stem].shape[2:]:
        raise ValueError('El stem del origen tiene un kernel incompatible')
    updates = {stem:torch.cat((src[stem],src[stem].mean(dim=1,keepdim=True)),dim=1)
                       if (source_ch,channels)==(3,4) else src[stem]}
    full, partial, reset = [stem], {}, {}
    head = model.model[-1]
    classifier = f'model.{head.i}.cv3.'
    output_keys = {f'{classifier}{i}.{len(branch)-1}.{kind}'
                   for i,branch in enumerate(head.cv3) for kind in ('weight','bias')}
    for key,value in dst.items():
        if key==stem:
            continue
        original = src.get(key)
        if key.startswith(classifier) and not mapped:
            reset[key] = 'sin_correspondencia_semantica'
            continue
        if key in output_keys:
            if original is None or original.ndim!=value.ndim or original.shape[1:]!=value.shape[1:]:
                reset[key] = 'salida_incompatible'
                continue
            target = value.clone()
            for old,new in mapped.values():
                target[new].copy_(original[old])
            updates[key] = target
            partial[key] = {'copied':list(mapped),'initialized':[n for n in names.values() if n not in mapped]}
        elif original is None or original.shape!=value.shape:
            reset[key] = 'forma_incompatible'
        else:
            updates[key] = original
            full.append(key)
    model.load_state_dict(updates,strict=False)
    torch.testing.assert_close(model.model[0].conv.weight,updates[stem],rtol=0,atol=0)
    for key in partial:
        torch.testing.assert_close(model.state_dict()[key],updates[key],rtol=0,atol=0)
    regression = f'model.{head.i}.cv2.'
    if any(key.startswith(regression) and key not in full for key in dst):
        raise RuntimeError('Se perdió una capa de regresión compatible')
    model.transfer_report = {
        'source_channels':source_ch, 'target_channels':channels,
        'stem':'rgb_exact_plus_rgb_mean' if source_ch!=channels else 'rgbt_exact' if channels==4 else 'rgb_exact',
        'initialization_verified':True, 'learned_thermal_preserved':source_ch==channels==4,
        'source_classes':source_names, 'target_classes':names, 'semantic_candidates':mapped,
        'compatible_state_entries':len(updates), 'copied':full,
        'classifier_rows':partial, 'reinitialized':reset,
    }
    return model
