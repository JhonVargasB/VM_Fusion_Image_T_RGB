"""Registro fijo e inferencia RGB-T en directo sobre los MP4 del video 5."""

import argparse
import json
from contextlib import ExitStack
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

import cv2
import numpy as np

from src.transfer_data import DATA_ROOT, PROJECT_DIR

SIZE = (640, 480)
VIDEOS = DATA_ROOT / 'videos'
MATRIX = PROJECT_DIR / 'configuracion/video5_H_ir_to_rgb_640x480.npy'


def open_video(path, stack):
    video = cv2.VideoCapture(str(path))
    stack.callback(video.release)
    fps = video.get(cv2.CAP_PROP_FPS)
    if not video.isOpened() or not np.isfinite(fps) or fps <= 0:
        raise ValueError(f'No se pudo abrir {path}')
    return video, fps


def registered_pairs(args, matrix):
    with ExitStack() as stack:
        rgb_video, rgb_fps = open_video(args.rgb, stack)
        ir_video, ir_fps = open_video(args.thermal, stack)
        first = round(args.start * rgb_fps)
        rgb_video.set(cv2.CAP_PROP_POS_FRAMES, first)
        ir_index = max(0, round((first / rgb_fps + args.offset) * ir_fps))
        ir_video.set(cv2.CAP_PROP_POS_FRAMES, ir_index)
        thermal = None
        frame = first
        while True:
            if args.frames is not None and (frame-first)//args.step >= args.frames:
                return
            ok, raw_rgb = rgb_video.read()
            if not ok:
                return
            timestamp = frame / rgb_fps
            target = max(0, round((timestamp + args.offset) * ir_fps))
            while ir_index < target:
                if not ir_video.grab():
                    return
                ir_index += 1
            if ir_index == target:
                ok, thermal = ir_video.read()
                if not ok:
                    return
                ir_index += 1
            rgb = cv2.resize(raw_rgb, SIZE)
            gray = cv2.resize(cv2.cvtColor(thermal, cv2.COLOR_BGR2GRAY), SIZE)
            started = monotonic()
            aligned = cv2.warpPerspective(gray, matrix, SIZE)
            yield timestamp, rgb, gray, aligned, {'homografia_ms': 1000*(monotonic()-started)}
            for _ in range(args.step-1):
                if not rgb_video.grab():
                    return
            frame += args.step


def detector(args):
    import torch
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.nms import non_max_suppression
    from experiments.train_transfer import device_for

    device = device_for(args.device)
    model, _ = load_checkpoint(args.weights, device=device, fuse=True)
    if model.yaml.get('rgbt_attention') != 'cpca_p3':
        raise ValueError('Se requiere un checkpoint M6 de cuatro canales')
    model.eval()

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    @torch.inference_mode()
    def predict(rgb, thermal, panels):
        started = monotonic()
        image = np.dstack((cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB), thermal))
        # La entrada de entrenamiento conserva 640x480 y rellena arriba y abajo.
        tensor = torch.from_numpy(image).permute(2, 0, 1).to(device, dtype=torch.float32)[None] / 255
        tensor = torch.nn.functional.pad(tensor, (0, 0, 80, 80), value=114/255)
        sync()
        prepared = monotonic()
        output = model(tensor)
        sync()
        inferred = monotonic()
        pred = non_max_suppression(output, args.confidence, .7)[0].cpu().numpy()
        suppressed = monotonic()
        for x1, y1, x2, y2, confidence, cid in pred:
            x1,x2=np.clip(np.rint([x1,x2]),0,SIZE[0]-1).astype(int)
            y1,y2=np.clip(np.rint([y1-80,y2-80]),0,SIZE[1]-1).astype(int)
            if x2 <= x1 or y2 <= y1:
                continue
            color=(50,180,255) if model.names[int(cid)]=='fire' else (115,230,100)
            for canvas in panels:
                cv2.rectangle(canvas,(x1,y1),(x2,y2),color,2)
                cv2.putText(canvas,f'{model.names[int(cid)]} {confidence:.2f}',(x1,max(15,y1-4)),
                            cv2.FONT_HERSHEY_SIMPLEX,.52,color,1,cv2.LINE_AA)
        return {'preparacion_tensor_ms':1000*(prepared-started),
                'inferencia_ms':1000*(inferred-prepared),
                'nms_y_copia_ms':1000*(suppressed-inferred)}
    return predict


def panels(rgb, raw, registered, mask, timestamp, predict=None):
    composed = rgb.copy()
    color = cv2.applyColorMap(registered, cv2.COLORMAP_INFERNO)
    mix = cv2.addWeighted(rgb,.58,color,.42,0)
    composed[mask] = mix[mask]
    timing = predict(rgb, registered, (rgb, composed)) if predict else {}
    views = [rgb,cv2.cvtColor(raw,cv2.COLOR_GRAY2BGR),composed]
    for view,title in zip(views,(f'RGB | {timestamp:.2f} s','Termica sin registro','Termica registrada sobre RGB')):
        cv2.rectangle(view,(0,0),(SIZE[0],28),(24,24,24),-1)
        cv2.putText(view,title,(8,19),cv2.FONT_HERSHEY_SIMPLEX,.56,(255,255,255),1,cv2.LINE_AA)
    return np.hstack(views), timing


def report_timing(samples, args):
    if not samples:
        raise RuntimeError('El video no produjo fotogramas')
    warmup = min(5, max(0,len(samples)-1))
    measured = samples[warmup:]
    stats = {}
    for stage in measured[0]:
        values = [sample[stage] for sample in measured]
        stats[stage] = {'media':float(np.mean(values)), 'p50':float(np.median(values)),
                        'p95':float(np.percentile(values,95))}
    result = {'pares_procesados':len(samples), 'pares_medidos':len(measured),
              'pares_calentamiento':warmup, 'salto':args.step, 'dispositivo':args.device,
              'fps_procesamiento':1000/stats['total_ms']['media'], 'tiempos':stats}
    print(f"{len(samples)} pares | {len(measured)} medidos tras calentamiento", flush=True)
    for name, stat in stats.items():
        print(f"{name}: media {stat['media']:.2f} | p50 {stat['p50']:.2f} | p95 {stat['p95']:.2f}")
    print(f"Rendimiento sin espera de reproducción: {result['fps_procesamiento']:.2f} FPS")
    if args.metrics:
        args.metrics.parent.mkdir(parents=True,exist_ok=True)
        with args.metrics.open('x') as output:
            json.dump(result,output,indent=2)


def play_local(frames, args):
    samples=[]
    clock=monotonic()
    window='Video 5 RGB-T | Q o Esc para salir'
    if not args.benchmark:
        cv2.namedWindow(window,cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window,1440,420)
    try:
        for timestamp,view,timing in frames:
            samples.append(timing)
            if args.benchmark:
                continue
            if 'inferencia_ms' in timing:
                label=f"M6 {timing['inferencia_ms']:.1f} ms | total {timing['total_ms']:.1f} ms"
                cv2.rectangle(view,(SIZE[0]*2,30),(SIZE[0]*3,58),(24,24,24),-1)
                cv2.putText(view,label,(SIZE[0]*2+8,50),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
            cv2.imshow(window,view)
            delay=max(1,round(1000*(timestamp-args.start-(monotonic()-clock))))
            if cv2.waitKey(delay) & 0xff in (27,ord('q')) or cv2.getWindowProperty(window,cv2.WND_PROP_VISIBLE)<1:
                break
    finally:
        if not args.benchmark:
            cv2.destroyAllWindows()
    report_timing(samples,args)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rgb',type=Path,default=VIDEOS/'video5_RGB.MP4')
    parser.add_argument('--thermal',type=Path,default=VIDEOS/'video5_T.mp4')
    parser.add_argument('--matrix',type=Path,default=MATRIX)
    parser.add_argument('--start',type=float,default=0)
    parser.add_argument('--offset',type=float,default=0,help='Segundos de la térmica respecto al RGB')
    parser.add_argument('--step',type=int,default=3,help='Procesar un fotograma de cada N')
    parser.add_argument('--frames',type=int,help='Limitar la comprobación a N pares')
    parser.add_argument('--weights',type=Path,help='Añadir detección M6 al registro')
    parser.add_argument('--confidence',type=float,default=.25)
    parser.add_argument('--device',default='0')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--local',action='store_true',help='Abrir una ventana local (por defecto)')
    mode.add_argument('--benchmark',action='store_true',help='Medir sin ventana y sin esperar el tiempo del video')
    mode.add_argument('--port',type=int,help='Visor HTTP local')
    mode.add_argument('--snapshot',type=Path,help='Guardar el último fotograma de una prueba corta')
    parser.add_argument('--metrics',type=Path,help='Guardar las mediciones en un JSON nuevo')
    args=parser.parse_args()
    if args.metrics and args.metrics.exists():
        parser.error(f'El archivo de métricas ya existe: {args.metrics}')
    if not np.isfinite([args.start,args.offset,args.confidence]).all() or args.start<0 or args.step<1 or not 0<args.confidence<1:
        parser.error('Inicio, salto, desfase o confianza inválidos')
    if args.frames is not None and args.frames<1:
        parser.error('--frames debe ser positivo')
    if args.snapshot and args.frames is None:
        args.frames=1
    cv2.setNumThreads(2)
    matrix=np.load(args.matrix,allow_pickle=False)
    if matrix.shape!=(3,3) or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix)!=3:
        parser.error('Homografía inválida')
    mask=cv2.warpPerspective(np.ones(SIZE[::-1],np.uint8),matrix,SIZE,flags=cv2.INTER_NEAREST).astype(bool)
    if not mask.any():
        parser.error('La matriz no proyecta ningún píxel dentro del marco RGB')
    predict=detector(args) if args.weights else None
    print(f'Matriz fija IR a RGB: {args.matrix} | cobertura {mask.mean():.1%}',flush=True)

    def frames():
        pairs=registered_pairs(args,matrix)
        while True:
            started=monotonic()
            sample=next(pairs,None)
            if sample is None:
                return
            timestamp,rgb,raw,reg,registration=sample
            view,timing=panels(rgb,raw,reg,mask,timestamp,predict)
            yield timestamp,view,{**registration,**timing,'total_ms':1000*(monotonic()-started)}

    if not args.port and not args.snapshot:
        play_local(frames(),args)
        return

    if args.snapshot:
        if args.snapshot.exists():
            raise FileExistsError(args.snapshot)
        args.snapshot.parent.mkdir(parents=True,exist_ok=True)
        started=monotonic()
        last=None
        samples=[]
        for _,last,timing in frames():
            samples.append(timing)
        if last is None or not cv2.imwrite(str(args.snapshot),last):
            raise RuntimeError('No se pudo guardar la muestra')
        print(f'{len(samples)} pares en {monotonic()-started:.2f} s | {args.snapshot}')
        report_timing(samples,args)
        return

    class Viewer(BaseHTTPRequestHandler):
        def do_GET(self):
            path=urlsplit(self.path).path
            if path=='/':
                body=b'<!doctype html><meta charset="utf-8"><title>Video 5 RGB-T</title><style>body{background:#151515;color:white;font:16px system-ui;margin:12px}img{width:100%;height:auto}</style><h1>Video 5 RGB-T en directo</h1><img src="/stream" alt="RGB, termica original y superposicion registrada">'
                self.send_response(200)
                self.send_header('Content-Type','text/html; charset=utf-8')
                self.send_header('Content-Length',str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path!='/stream':
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header('Content-Type','multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control','no-store')
            self.end_headers()
            start=monotonic()
            try:
                for timestamp,view,_ in frames():
                    sleep(max(0,timestamp-args.start-(monotonic()-start)))
                    ok,jpeg=cv2.imencode('.jpg',view,[cv2.IMWRITE_JPEG_QUALITY,82])
                    if ok:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: '+
                                         str(jpeg.nbytes).encode()+b'\r\n\r\n'+jpeg.tobytes()+b'\r\n')
            except (BrokenPipeError,ConnectionResetError):
                pass

    with HTTPServer(('127.0.0.1',args.port),Viewer) as server:
        print(f'http://127.0.0.1:{args.port}/',flush=True)
        server.serve_forever()


if __name__=='__main__':
    main()
