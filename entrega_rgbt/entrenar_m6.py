"""Entrenamiento, validación, guardado y evaluación del M6 RGB–T."""

from copy import copy, deepcopy
from datetime import datetime
import json
from math import ceil
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch import nn
from ultralytics.cfg import get_cfg
from ultralytics.data import build_dataloader
from ultralytics.data.augment import Compose, Format, LetterBox, RandomFlip
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.tasks import DetectionModel, load_checkpoint
import yaml


# Rutas relativas al archivo. El YAML apunta al inventario de pares ya preparados.
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / 'salidas/datos_final/dataset.yaml'
PRUEBA = RAIZ / 'salidas/datos_video5/dataset.yaml'
PESOS_COCO = RAIZ / 'yolo11n.pt'
CLASES = {0: 'fire', 1: 'person'}
EPOCAS = 10
TAMANO = 640
LOTE = 2


# 1. ENTRADA Y AUMENTOS RGB–T
class AumentosRGBT:
    def __init__(self, tamano):
        self.relleno = LetterBox(new_shape=(tamano, tamano), scaleup=False)

    def __call__(self, muestra):
        escala = random.uniform(0.90, 1.15)
        dx, dy = (random.uniform(-0.05, 0.05) for _ in range(2))
        contraste = random.uniform(0.85, 1.15)
        brillo = random.uniform(-20, 20)
        # El brillo y el contraste de este paso actúan solo sobre RGB.
        imagen = muestra['img']
        rgb = (imagen[..., :3].astype(np.float32) - 127.5) * contraste + 127.5 + brillo
        imagen[..., :3] = np.rint(rgb).clip(0, 255).astype(np.uint8)

        # El relleno conserva la proporción. Después se aplica una sola matriz
        # afín a los cuatro canales para mantener el registro entre sensores.
        muestra = self.relleno(muestra)
        alto, ancho = muestra['img'].shape[:2]
        tx, ty = (1 - escala) * ancho / 2 + dx * ancho, (1 - escala) * alto / 2 + dy * alto
        matriz = np.array([[escala, 0, tx], [0, escala, ty]])
        muestra['img'] = cv2.warpAffine(muestra['img'], matriz, (ancho, alto), borderValue=(114,) * 4)

        # Transformar y recortar las cajas con la misma geometría de RGB y T.
        cajas = muestra['instances']
        cajas.convert_bbox(format='xyxy')
        cajas.denormalize(ancho, alto)
        cajas.scale(escala, escala)
        cajas.add_padding(tx, ty)
        cajas.clip(ancho, alto)
        muestra['cls'] = muestra['cls'][cajas.remove_zero_area_boxes()]
        return muestra


class ParesRGBT(YOLODataset):
    def __init__(self, *, data, **kwargs):
        self.pairs = json.loads(Path(data['rgbt_pairs']).read_text())
        super().__init__(data=data, **kwargs)

    def load_image(self, i, rect_mode=True):
        # Cada ID enlaza la imagen visible y su térmica en el mismo marco.
        par = self.pairs[Path(self.im_files[i]).stem]
        rgb = cv2.imread(par['rgb'], cv2.IMREAD_COLOR)
        termica = cv2.imread(par['ir'], cv2.IMREAD_GRAYSCALE)
        if rgb is None or termica is None or rgb.shape[:2] != termica.shape:
            raise ValueError(f'Par RGB–T inválido: {self.im_files[i]}')
        # OpenCV lee BGR. Al invertir esos tres canales obtenemos el orden del modelo.
        imagen = np.dstack((rgb[..., ::-1], termica))  # R, G, B, T
        alto, ancho = imagen.shape[:2]
        escala = self.imgsz / max(alto, ancho)
        destino = (ceil(ancho * escala), ceil(alto * escala)) if rect_mode else (self.imgsz, self.imgsz)
        if destino != (ancho, alto):
            imagen = cv2.resize(imagen, destino, interpolation=cv2.INTER_LINEAR)
        return imagen, (alto, ancho), imagen.shape[:2]

    def build_transforms(self, hyp=None):
        if self.augment:
            pasos = [AumentosRGBT(self.imgsz), RandomFlip(p=0.5, direction='horizontal')]
        else:
            pasos = [LetterBox(new_shape=(self.imgsz, self.imgsz), scaleup=False)]
        # Format prepara el tensor por canales y las cajas YOLO en xywh normalizado.
        pasos.append(Format(bbox_format='xywh', normalize=True, batch_idx=True, bgr=0.0))
        return Compose(pasos)


def aumentar_termica(lote):
    """Aumentar ganancia, contraste, desplazamiento y gamma sobre T."""
    imagen = lote['img'].clone()
    # ratio_pad identifica el área de imagen original. El ajuste térmico deja
    # el relleno tal como estaba y conserva las cajas y los canales visibles.
    regiones = {}
    for i, ((alto, ancho), ((rh, rw), (x, y))) in enumerate(zip(lote['ori_shape'], lote['ratio_pad'])):
        region = (int(y), int(x), round(alto * rh), round(ancho * rw))
        regiones.setdefault(region, []).append(i)
    for (y, x, alto, ancho), indices in regiones.items():
        canal = imagen[indices, 3:4, y:y+alto, x:x+ancho]
        minimo = canal.new_tensor([.85, .80, -.08, .80]).view(4, 1, 1, 1, 1)
        maximo = canal.new_tensor([1.15, 1.20, .08, 1.25]).view(4, 1, 1, 1, 1)
        muestra = torch.rand((4, len(indices), 1, 1, 1), device=canal.device, dtype=canal.dtype)
        # Se sortean cuatro parámetros por imagen del lote, en la escala [0, 1].
        ganancia, contraste, desplazamiento, gamma = minimo + muestra * (maximo - minimo)
        nivel = (canal * ganancia - .5) * contraste + .5 + desplazamiento
        imagen[indices, 3:4, y:y+alto, x:x+ancho] = nivel.clamp(0, 1).pow(gamma)
    return {**lote, 'img': imagen}


# 2. ARQUITECTURA M6: RAMAS RGB/T → FUSIÓN P2 → CPCA P3 → DETECT P3/P4/P5
class FusionP2(nn.Module):
    def __init__(self, rgb, termica, canales):
        super().__init__()
        self.rgb, self.thermal = rgb, termica
        # En P2 cada rama aporta 32 canales. Concatenar produce 64 y la
        # convolución 1×1 los proyecta de nuevo a 32 para el backbone compartido.
        self.projection = nn.Conv2d(2 * canales, canales, 1, bias=False)
        with torch.no_grad():
            # Al inicio la proyección conserva RGB y suma la mitad del aporte térmico.
            identidad = torch.eye(canales)
            self.projection.weight.copy_(torch.cat((identidad, .5 * identidad), dim=1)[..., None, None])

    def forward(self, imagen):
        rgb = self.rgb(imagen[:, :3])
        termica = self.thermal(imagen[:, 3:])
        return self.projection(torch.cat((rgb, termica), dim=1))


class CPCA(nn.Module):
    def __init__(self, canales):
        super().__init__()
        internos = max(canales // 16, 1)
        self.channel_mlp = nn.Sequential(nn.Conv2d(canales, internos, 1), nn.ReLU(),
                                         nn.Conv2d(internos, canales, 1))
        self.local = nn.Conv2d(canales, canales, 5, padding=2, groups=canales)
        self.spatial_branches = nn.ModuleList(
            nn.Sequential(nn.Conv2d(canales, canales, (1, k), padding=(0, k//2), groups=canales),
                          nn.Conv2d(canales, canales, (k, 1), padding=(k//2, 0), groups=canales))
            for k in (7, 11, 21)
        )
        self.mix = nn.Conv2d(canales, canales, 1)
        self.gain = nn.Parameter(torch.full((1, canales, 1, 1), .01))

    def forward(self, x):
        # Atención de canal: el promedio y el máximo espaciales generan un
        # peso por canal, compartido por todas sus posiciones.
        media = self.channel_mlp(x.mean(dim=(2, 3), keepdim=True))
        maximo = self.channel_mlp(x.amax(dim=(2, 3), keepdim=True))
        refinado = x * (media + maximo).sigmoid()
        # Atención espacial: una convolución local y ramas de 7, 11 y 21
        # agregan contexto a distintas escalas. La salida se suma al mapa original.
        local = self.local(refinado)
        espacial = local + sum(rama(local) for rama in self.spatial_branches)
        return x + self.gain * refinado * self.mix(espacial)


class P3ConAtencion(nn.Module):
    def __init__(self, bloque):
        super().__init__()
        self.block = bloque
        self.attention = CPCA(bloque.cv2.conv.out_channels)
        self.i, self.f = bloque.i, bloque.f
        self.type = f'{bloque.type} + CPCA'

    def forward(self, x):
        return self.attention(self.block(x))


def construir_m6(cfg, coco):
    """Conservar YOLO11n y copiar los pesos COCO compatibles."""
    modelo = DetectionModel(cfg or 'yolo11n.yaml', ch=4, nc=len(CLASES), verbose=False)
    if coco is None or coco.names.get(0) != 'person' or len(coco.names) != 80:
        raise ValueError('Coloca los pesos de YOLO11n COCO en yolo11n.pt.')
    if any(coco.yaml.get(k) != modelo.yaml[k] for k in ('backbone', 'head')):
        raise ValueError('Los pesos COCO deben tener el mismo grafo YOLO11n.')

    # Transferir por nombre y forma conserva las capas compatibles del backbone,
    # el neck y la regresión de cajas. Los clasificadores se adaptan a dos clases.
    origen = coco.state_dict()
    destino = modelo.state_dict()
    compatibles = {k: v for k, v in origen.items() if k in destino and v.shape == destino[k].shape}
    cabeza = modelo.model[-1]
    for i, rama in enumerate(cabeza.cv3):
        for tipo in ('weight', 'bias'):
            clave = f'model.{cabeza.i}.cv3.{i}.{len(rama)-1}.{tipo}'
            # Copiar la fila persona cuando la forma del clasificador coincide.
            if origen[clave].shape[1:] == destino[clave].shape[1:]:
                destino[clave][1].copy_(origen[clave][0])
                compatibles[clave] = destino[clave]
    modelo.load_state_dict(compatibles, strict=False)

    # Las dos convoluciones iniciales de YOLO11n se duplican hasta P2.
    rgb = nn.Sequential(deepcopy(coco.model[0]), deepcopy(modelo.model[1]))
    termica = deepcopy(rgb)
    # La primera convolución térmica recibe un canal y parte del promedio
    # de los tres filtros RGB. La segunda parte de los mismos pesos de P2.
    termica[0].conv.weight = nn.Parameter(rgb[0].conv.weight.detach().mean(1, keepdim=True))
    termica[0].conv.in_channels = 1
    p2 = modelo.model[1].conv.out_channels
    for i, bloque in ((0, FusionP2(rgb, termica, p2)), (1, nn.Identity())):
        anterior = modelo.model[i]
        bloque.i, bloque.f = anterior.i, anterior.f
        bloque.type = type(bloque).__name__
        modelo.model[i] = bloque

    # Detect consume la salida P3 con CPCA, además de P4 y P5.
    p3 = cabeza.f[0]
    modelo.model[p3] = P3ConAtencion(modelo.model[p3])
    modelo.names = CLASES
    modelo.yaml.update(rgbt_fusion='p2_concat', rgbt_attention='cpca_p3')
    return modelo


# 3. ENTRENAMIENTO, VALIDACIÓN Y GUARDADO
class ValidacionM6(DetectionValidator):
    def get_stats(self):
        stats = super().get_stats()
        # fitness es el criterio que emplea el entrenador para guardar best.pt.
        stats['fitness'] = stats['metrics/mAP50-95(B)']
        return stats


class EntrenadorM6(DetectionTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        return construir_m6(cfg, weights)

    def build_dataset(self, img_path, mode='train', batch=None):
        # La misma clase de datos se usa en train y val. augment activa
        # la geometría y el ajuste RGB exclusivamente durante el entrenamiento.
        return ParesRGBT(img_path=img_path, imgsz=TAMANO, batch_size=batch or LOTE,
                         augment=mode == 'train', hyp=copy(self.args), rect=False,
                         stride=32, pad=0.0, task='detect', data=self.data, cache=False)

    def preprocess_batch(self, batch):
        # Ultralytics convierte el lote a float y normaliza los cuatro canales.
        return aumentar_termica(super().preprocess_batch(batch))

    def get_validator(self):
        self.loss_names = ('box_loss', 'cls_loss', 'dfl_loss')
        return ValidacionM6(self.test_loader, save_dir=self.save_dir, args=copy(self.args),
                            _callbacks=self.callbacks)


# 4. EVALUACIÓN DEL MEJOR CHECKPOINT
def evaluar(checkpoint, archivo, split, salida):
    datos = yaml.safe_load(archivo.read_text())
    ruta = Path(datos['path']) / datos[split]
    # El validador de Ultralytics exige las claves train y val, incluso
    # cuando recibe un cargador externo que solo lee la partición test.
    if 'train' not in datos or 'val' not in datos:
        archivo = salida / f'particion_{split}.yaml'
        archivo.write_text(yaml.safe_dump({'train': str(ruta), 'val': str(ruta), **datos}))
    args = get_cfg(overrides={'data': str(archivo), 'split': split, 'imgsz': TAMANO, 'batch': LOTE,
                             'workers': 0, 'device': '0', 'plots': False, 'conf': .001, 'iou': .7})
    dataset = ParesRGBT(img_path=str(ruta), imgsz=TAMANO, batch_size=LOTE, augment=False,
                        hyp=args, rect=False, stride=32, pad=0.0, task='detect', data=datos, cache=False)
    loader = build_dataloader(dataset, LOTE, 0, shuffle=False)
    validador = ValidacionM6(loader, save_dir=salida, args=args)
    # Cargar el mejor checkpoint y volver a medirlo sin aumentos. El validador
    # compara las predicciones con las etiquetas de la partición solicitada.
    validador(model=checkpoint)
    metricas = validador.metrics
    detalle = {'pares': len(dataset), 'global': metricas.results_dict, 'clases': {
        CLASES[i]: dict(zip(('precision', 'recall', 'ap50', 'ap50_95'), metricas.class_result(j)))
        for j, i in enumerate(metricas.ap_class_index)
    }}
    (salida / f'evaluacion_{split}.json').write_text(json.dumps(detalle, indent=2, default=float) + '\n')


def entrenar():
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA no está disponible para entrenar el M6.')
    datos = yaml.safe_load(DATOS.read_text())
    if datos['names'] != CLASES or datos['channels'] != 4:
        raise ValueError('El dataset requiere cuatro canales y las clases fuego y persona.')
    raiz_datos = Path(datos['path'])
    inventario = json.loads(Path(datos['rgbt_pairs']).read_text())
    revisiones = [json.loads(linea) for linea in (raiz_datos / 'manifest.jsonl').read_text().splitlines()]
    if {fila['id'] for fila in revisiones} != set(inventario):
        raise ValueError('El manifiesto debe coincidir con el inventario de pares.')
    validacion = [par for par in inventario.values() if par['split'] == 'val']
    if len(validacion) != 1623 or any(par['video_id'] != 'video1' for par in validacion):
        raise ValueError('El reparto requiere la validación completa del video 1.')
    if any(fila['split'] == 'train' and fila['method'] != 'team_verified' for fila in revisiones):
        raise ValueError('El entrenamiento requiere anotaciones verificadas.')
    if any(par['split'] == 'train' and par['video_id'] in ('video1', 'video9')
           for par in inventario.values()):
        raise ValueError('Se encontraron pares reservados en el entrenamiento.')

    entrenador = EntrenadorM6(overrides={
        'model': 'yolo11n.yaml', 'data': str(DATOS), 'pretrained': str(PESOS_COCO),
        'epochs': EPOCAS, 'imgsz': TAMANO, 'batch': LOTE, 'device': '0',
        # SGD usa la tasa inicial de la corrida original y su momento.
        'optimizer': 'SGD', 'lr0': .001, 'momentum': .937, 'weight_decay': .0005,
        'nbs': LOTE, 'warmup_epochs': 0, 'patience': 0, 'seed': 42, 'deterministic': True,
        'amp': False, 'workers': 0, 'cache': False, 'rect': False, 'close_mosaic': 0,
        # save_period=1 conserva los pesos de cada época, además de best y last.
        'save': True, 'save_period': 1, 'plots': False,
        'project': str(RAIZ / 'runs/m6_reviewed'),
        'name': datetime.now().strftime('train_m6_%Y%m%d_%H%M%S_%f'),
    })
    # Ultralytics valida cada época y guarda best.pt, last.pt y cada época.
    entrenador.train()

    # Medir el checkpoint elegido sin aumentos en entrenamiento y validación.
    evaluar(entrenador.best, DATOS, 'train', entrenador.save_dir)
    evaluar(entrenador.best, DATOS, 'val', entrenador.save_dir)
    # El test se evalúa después de elegir el checkpoint con validación.
    if PRUEBA.is_file():
        prueba = yaml.safe_load(PRUEBA.read_text())
        pares_test = json.loads(Path(prueba['rgbt_pairs']).read_text())
        rgb_train = {Path(par['rgb']).resolve() for par in inventario.values() if par['split'] == 'train'}
        if any(Path(par['rgb']).resolve() in rgb_train or sid in inventario
               for sid, par in pares_test.items()):
            raise ValueError('El test comparte fotogramas con el reparto de desarrollo.')
        evaluar(entrenador.best, PRUEBA, 'test', entrenador.save_dir)


if __name__ == '__main__':
    # Fijar el nombre importable de las clases que se guardan en el checkpoint.
    from entrenar_m6 import entrenar

    entrenar()
