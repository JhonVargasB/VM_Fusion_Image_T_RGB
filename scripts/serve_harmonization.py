"""Servir el visor actual sobre un piloto existente, sin escribir en el piloto."""

import argparse
from errno import EADDRINUSE
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from mimetypes import guess_type
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np
from PIL import Image


TEMPLATE = Path(__file__).with_name('harmonization_review.html')
OLD_ROOT = Path('/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset')


def resolve_media(item, directory, key, media_root=None):
    original = item['paths'].get(key)
    link = item['viewer'].get(key)
    if original:
        source = Path(original)
        if source.is_file():
            return source
        if media_root is not None and source.is_relative_to(OLD_ROOT):
            relocated = media_root / source.relative_to(OLD_ROOT)
            if relocated.is_file():
                return relocated
    if link and (directory / link).is_file():
        return directory / link
    raise FileNotFoundError(original or key)


def training_png(item):
    path = item['paths'].get('thermal')
    if not path:
        raise FileNotFoundError('No hay canal térmico')
    # Misma lectura que PairedDataset antes de redimensionar y normalizar.
    plane = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if plane is None or plane.dtype != np.uint8 or plane.shape != (item['height'], item['width']):
        raise ValueError('Canal térmico incompatible')
    ok, png = cv2.imencode('.png', plane)
    if not ok:
        raise ValueError('No se pudo codificar el canal térmico')
    return png.tobytes()


def radiometric_samples(item):
    path = item['paths'].get('tiff')
    if item['dataset'] != 'ignite' or not path:
        raise FileNotFoundError('No hay TIFF radiométrico de IGNITE')
    with Image.open(path) as tiff:
        plane = np.asarray(tiff)
    if plane.dtype.kind != 'u' or plane.dtype.itemsize != 2 or plane.shape != (item['height'], item['width']):
        raise ValueError('TIFF radiométrico incompatible')
    return plane.astype('<u2', copy=False).tobytes()


class ReviewHandler(SimpleHTTPRequestHandler):
    def __init__(self, *args, directory, items, reference, audit, media_root, **kwargs):
        self.items, self.reference, self.media_root = items, reference, media_root
        self.audit = audit
        super().__init__(*args, directory=str(directory), **kwargs)

    def respond(self, content, mime):
        self.send_response(HTTPStatus.OK)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(content)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        if self.command != 'HEAD':
            self.wfile.write(content)

    def route(self):
        request = urlsplit(self.path)
        if request.path == '/review.html':
            self.respond(TEMPLATE.read_bytes(), 'text/html; charset=utf-8')
            return True
        if request.path == '/viewer/reference.json' and self.reference is not None:
            self.respond(self.reference,'application/json; charset=utf-8')
            return True
        if request.path == '/viewer/audit.json' and self.audit is not None:
            self.respond(self.audit[0],'application/json; charset=utf-8')
            return True
        params = parse_qs(request.query)
        catalog = self.audit[1] if self.audit and params.get('catalog')==['audit'] else self.items
        if request.path == '/viewer/homography':
            from scripts.viewer_homography import manual_preview, preview, propose
            pair = catalog.get(params.get('id',[''])[0])
            if not pair:
                self.send_error(HTTPStatus.NOT_FOUND)
                return True
            item, directory = pair
            try:
                if item['dataset']!='flame2_dt' or item['source_split']!='train':
                    raise ValueError('Disponible en pares de entrenamiento de FLAME2-DT')
                method=params.get('method',['homography'])[0]
                if method not in ('homography','similarity','loftr','manual'):
                    raise ValueError('Método de registro desconocido')
                if 'saved_matrix' in params:
                    matrix=np.asarray(json.loads(params['saved_matrix'][0]),dtype=float)
                    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:
                        raise ValueError('Matriz guardada inválida')
                    thermal=cv2.imread(str(resolve_media(item,directory,'thermal_original',self.media_root)))
                    if thermal is None:
                        raise ValueError('Térmica no disponible')
                    result=preview(thermal,matrix,'Ajuste guardado',False,0,0)
                elif method=='manual':
                    thermal=cv2.imread(str(resolve_media(item,directory,'thermal_original',self.media_root)))
                    if thermal is None:
                        raise ValueError('Térmica no disponible')
                    result=manual_preview(thermal,json.loads(params.get('points',['[]'])[0]))
                else:
                    result = propose(*(resolve_media(item,directory,key,self.media_root)
                                       for key in ('rgb','thermal_original','thermal')),method=method)
            except (OSError, ValueError, RuntimeError, ImportError, cv2.error) as error:
                result = {'error':str(error)}
            self.respond(json.dumps(result).encode(),'application/json; charset=utf-8')
            return True
        readers = {
            '/viewer/thermal.png': (training_png, 'image/png'),
            '/viewer/radiometric': (radiometric_samples, 'application/octet-stream'),
        }
        if request.path not in readers and request.path != '/viewer/media':
            return False
        key = params.get('kind',[''])[0] if request.path == '/viewer/media' else (
            'thermal' if request.path == '/viewer/thermal.png' else 'tiff')
        pair = catalog.get(params.get('id',[''])[0])
        if pair is None or (request.path == '/viewer/media' and key not in ('rgb','thermal_original','mask')):
            self.send_error(HTTPStatus.NOT_FOUND)
            return True
        item, directory = pair
        try:
            path = resolve_media(item,directory,key,self.media_root)
            if request.path == '/viewer/media':
                mime = guess_type(path.name)[0] or 'application/octet-stream'
                content = path.read_bytes()
            else:
                read,mime = readers[request.path]
                content = read({**item,'paths':{**item['paths'],key:str(path)}})
        except (OSError, ValueError):
            self.send_error(HTTPStatus.NOT_FOUND, 'Representacion no disponible')
        else:
            self.respond(content, mime)
        return True

    def do_GET(self):
        if not self.route():
            super().do_GET()

    def do_HEAD(self):
        if not self.route():
            super().do_HEAD()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--port', type=int, default=8766)
    parser.add_argument('--reference-directory',type=Path,help='Piloto de referencia con RGBT-3M')
    parser.add_argument('--audit-directory',type=Path,help='Cola adicional de auditoría sobre el mismo puerto')
    parser.add_argument('--media-root',type=Path,help='Raíz del dataset si el volumen DATOS cambió de ubicación')
    args = parser.parse_args()
    manifest = json.loads((args.directory / 'pilot.json').read_text(encoding='utf-8'))
    items = {item['id']: (item,args.directory) for item in manifest['items']}
    reference = None
    reference_dir = args.reference_directory or args.directory.parent/'harmonization_pilot_v1'
    if not any(item['dataset']=='rgbt3m' for item in manifest['items']) and (reference_dir/'pilot.json').is_file():
        source = json.loads((reference_dir/'pilot.json').read_text(encoding='utf-8'))
        subset = [item for item in source['items'] if item['dataset']=='rgbt3m']
        items.update({item['id']:(item,reference_dir) for item in subset})
        reference = json.dumps({**source,'items':subset},ensure_ascii=False).encode()
    audit_dir = args.audit_directory or args.directory.parent/'rgbt_data_audit_pilot'
    audit = None
    if audit_dir.resolve()!=args.directory.resolve() and (audit_dir/'pilot.json').is_file():
        raw = (audit_dir/'pilot.json').read_bytes()
        queue = json.loads(raw)
        audit = raw,{item['id']:(item,audit_dir) for item in queue['items']}

    def handler(*request):
        return ReviewHandler(*request, directory=args.directory, items=items,reference=reference,audit=audit,media_root=args.media_root)

    try:
        server = ThreadingHTTPServer(('127.0.0.1', args.port), handler)
    except OSError as error:
        if error.errno != EADDRINUSE:
            raise
        parser.exit(1, f'El puerto {args.port} ya está ocupado. Si el visor está abierto, '
                    f'úsalo en http://127.0.0.1:{args.port}/review.html. '
                    'Si el puerto pertenece a otro servicio, detén ese servicio o elige otro con --port.\n')
    with server:
        print(f'Visor en http://127.0.0.1:{server.server_port}/review.html', flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
