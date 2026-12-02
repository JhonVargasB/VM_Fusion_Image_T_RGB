"""Lanzar y comparar las variantes térmicas de M5 con el protocolo del video 1."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
MODULE = 'experiments.thermal_profiles'
PROFILES = {'a0': ('a0', None), 'a1': ('a1', None), **{
    f'{name}-w{window}': (name, window)
    for name in ('a3', 'a4') for window in (15, 31, 63)
}}
DISTORTIONS = ('photometric', 'invert')
METRICS = ('precision', 'recall', 'ap50', 'ap50_95')
EVALUATION = 'thermal_matrix_evaluation'
BENCHMARK = 'thermal_matrix_benchmark'


def train_args(profile, fusion, epochs, device, weights=None):
    name, window = PROFILES[profile]
    args = ['--profile', name, '--fusion', fusion, '--device', device]
    if window is not None:
        args += ['--window', str(window)]
    if epochs is not None:
        args += ['--epochs', str(epochs)]
    if weights is not None:
        args += ['--weights', str(weights.expanduser().resolve())]
    return args


def run_thermal(args):
    subprocess.run([sys.executable, '-m', MODULE, *args], cwd=PROJECT, check=True)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def completed_run(folder):
    stage = read_json(folder/'stage.json')
    configuration = stage['configuration']
    model = configuration['model']
    if (stage['stage'] != 'train' or stage['checkpoint_selection'] != 'video1_fire_ap50_95'
            or model['model'] != 'yolo11n' or model['channels'] != 4
            or model['classes'] != ['smoke', 'fire', 'person']
            or model['fusion'] not in ('concat', 'spatial')):
        raise ValueError(f'Corrida fuera del protocolo M5 térmico: {folder}')
    thermal = stage['thermal']
    profile = next((key for key, pair in PROFILES.items()
                    if pair == (thermal['profile'], thermal['window'])), None)
    if profile is None:
        raise ValueError(f'Tratamiento desconocido: {folder}')
    checkpoint = folder/'weights/best.pt'
    completion = folder/'complete.json'
    if not completion.is_file() or not checkpoint.is_file():
        raise ValueError(f'Falta completar la corrida con best.pt: {folder}')
    complete = read_json(completion)
    summary = read_json(folder/'validation_summary.json')
    budget = complete['budget']
    if (complete['transfer_key'] != stage['transfer_key']
            or summary['checkpoint'] != 'weights/best.pt'
            or summary['videos'] != [1] or summary['images'] != 1623 or summary['split'] != 'val'
            or summary['dataset_fingerprint'] != stage['dataset_fingerprint']
            or summary['epochs_completed'] != budget['epochs_completed']
            or budget['epochs_completed'] != configuration['settings']['epochs']):
        raise ValueError(f'Validación o presupuesto incompatible: {folder}')
    protocol = {
        'dataset': stage['dataset_fingerprint'], 'weights': stage['source_sha256'],
        'device': stage['device'], 'gpu': stage['gpu'], 'software': stage['software'],
        'settings': configuration['settings'], 'augmentation': configuration['augmentation'],
        'thermal_settings': {key: value for key, value in thermal.items()
                             if key not in ('profile', 'window')},
        'samples': budget['samples'], 'updates': budget['updates'],
    }
    return (profile, model['fusion']), protocol, summary


def detection_metrics(classes, folder, frames):
    size = read_json(folder/'fire_by_size.json')
    points = read_json(folder/'fire_operating_points.json')
    if points['frames'] != frames or points['iou'] != size['iou']:
        raise ValueError(f'Los conteos no corresponden a la evaluación: {folder}')
    scores = {f'{name}_{key}': classes[name][key] for name in ('fire', 'smoke', 'person')
              for key in METRICS}
    scores.update({
        'fire_small_recall_at_fixed_conf': size['fire']['small']['recall'],
        'fire_fp_per_100_at_fixed_conf': 100 * size['errors']['fire_fp'] / frames,
    })
    for rule, suffix in (('best_at_precision', 'at_min_precision'), ('best_within_fp_budget', 'within_fp_budget')):
        point = points[rule] or {}
        for key in ('recall', 'small_recall', 'fp_per_100_frames', 'confidence'):
            scores[f'fire_{key}_{suffix}'] = point.get(key)
    criteria = {
        'iou': size['iou'], 'fixed_confidence': size['confidence'],
        'size_thresholds_relative_to_source': size['size_thresholds_relative_to_source'],
        'min_precision': points['min_precision'], 'max_fire_fp_budget': points['max_fire_fp_budget'],
        'fire_targets': points['targets'],
    }
    return scores, criteria


def checkpoint_digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def collect_metrics(folder, identity, summary):
    profile, fusion = identity
    base = {'profile': profile, 'fusion': fusion, 'run': str(folder)}
    classes = {item['class_name']: item for item in summary['classes']}
    scores, criteria = detection_metrics(classes, folder, summary['images'])
    rows = [{**base, 'condition': 'clean', **scores}]
    evaluation = folder/EVALUATION
    benchmark = folder/BENCHMARK/'efficiency.json'
    sha = checkpoint_digest(folder/'weights/best.pt') if evaluation.exists() or benchmark.exists() else None
    name, window = PROFILES[profile]
    trained = {'name': name, 'window': window}
    if evaluation.exists():
        for condition in DISTORTIONS:
            subfolder = evaluation/condition
            test = read_json(subfolder/'summary.json')
            if (test['checkpoint_sha256'] != sha or test['video'] != 1 or test['pairs'] != summary['images']
                    or test['perturbation'] != condition or test['fusion'] != fusion
                    or test['trained'] != trained or test['input'] != trained or test['frozen_profile_override']):
                raise ValueError(f'Evaluación fuera del protocolo: {subfolder}')
            stress_scores, stress_criteria = detection_metrics(test['classes'], subfolder, test['pairs'])
            if stress_criteria != criteria:
                raise ValueError(f'Criterio de detección diferente: {subfolder}')
            rows.append({**base, 'condition': condition, **stress_scores})
    cost = None
    if benchmark.exists():
        data = read_json(benchmark)
        if data['checkpoint_sha256'] != sha or data['video'] != 1:
            raise ValueError(f'Benchmark fuera del protocolo: {benchmark}')
        inference = {'name': 'a0' if name == 'a1' else name, 'window': window}
        latency = next(item['latency'] for item in data['results'] if item['profile'] == inference)
        cost = {
            **base, **{key: data[key] for key in ('parameters', 'network_gflops', 'flops_method')},
            **{f'{stage}_{stat}': value for stage, measures in latency.items() for stat, value in measures.items()},
        }
        criteria['benchmark'] = {key: data[key] for key in
                                 ('device', 'gpu', 'imgsz', 'batch', 'fp32_fused', 'warmup',
                                  'repeats', 'nms_conf', 'nms_iou', 'flops_method')}
    return rows, criteria, cost


def effects(rows, candidate):
    metrics = {}
    for condition in sorted({row['condition'] for row in rows}):
        grid = {(row['profile'], row['fusion']): row for row in rows if row['condition'] == condition}
        if len(grid) != 4:
            continue
        base, treated = grid['a0', 'concat'], grid[candidate, 'concat']
        gate_base, gate_treated = grid['a0', 'spatial'], grid[candidate, 'spatial']
        metrics[condition] = {}
        keys = [key for key in base if key.endswith(METRICS) or 'recall_' in key or '_fp_per_100_' in key]
        for key in keys:
            values = [row[key] for row in (base, treated, gate_base, gate_treated)]
            if any(value is None for value in values):
                continue
            a, b, c, d = values
            metrics[condition][key] = {
                'thermal_with_concat': b-a, 'gate_with_a0': c-a, 'gate_with_treatment': d-b,
                'interaction': (d-b)-(c-a),
            }
    return metrics


def compare(folders, output, adaptive=None):
    runs = {}
    rows, costs = [], []
    reference = criteria_reference = benchmark_reference = None
    for folder in folders:
        identity, protocol, summary = completed_run(folder)
        if identity in runs:
            raise ValueError(f'Dos corridas para la misma condición: {identity}')
        if reference is not None and protocol != reference:
            differences = [key for key in reference if reference[key] != protocol[key]]
            raise ValueError(f'Presupuesto o configuración diferente en {folder}: {", ".join(differences)}')
        reference = protocol
        measured, criteria, cost = collect_metrics(folder, identity, summary)
        benchmark_criteria = criteria.pop('benchmark', None)
        if criteria_reference is not None and criteria != criteria_reference:
            raise ValueError(f'Criterios de métricas diferentes en {folder}')
        criteria_reference = criteria
        if cost is not None:
            if benchmark_reference is not None and benchmark_criteria != benchmark_reference:
                raise ValueError(f'Configuración de latencia diferente en {folder}')
            benchmark_reference = benchmark_criteria
            costs.append(cost)
        rows.extend(measured)
        runs[identity] = folder
    if adaptive:
        expected = {(profile, fusion) for profile in ('a0', adaptive) for fusion in ('concat', 'spatial')}
        if set(runs) != expected:
            raise ValueError('La ablación requiere las cuatro celdas A0 y tratamiento, con concat y spatial')
    elif ('a0', 'concat') not in runs or len(runs) < 2 or any(fusion != 'concat' for _, fusion in runs):
        raise ValueError('Incluye A0 y al menos otro tratamiento, todos con la fusión concat')

    report = {
        'video': 1, 'frames': 1623, 'protocol': reference, 'criteria': criteria_reference,
        'benchmark_criteria': benchmark_reference,
        'missing_robustness': [str(path) for path in runs.values() if not (path/EVALUATION).exists()],
        'missing_latency': [str(path) for path in runs.values() if not (path/BENCHMARK/'efficiency.json').is_file()],
        'adaptive_treatment': adaptive, 'adaptive_effects': effects(rows, adaptive) if adaptive else None,
    }
    output.mkdir(parents=True)
    for filename, table in (('metrics.csv', rows), ('latency.csv', costs)):
        if table:
            with (output/filename).open('x', newline='', encoding='utf-8') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(table[0]))
                writer.writeheader()
                writer.writerows(table)
    with (output/'protocol.json').open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


def positive(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError('Indica un entero positivo')
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='mode', required=True)
    listing = modes.add_parser('list', help='Mostrar los comandos de entrenamiento')
    listing.add_argument('--epochs', type=positive, default=10)
    listing.add_argument('--device', default='0')
    listing.add_argument('--adaptive-treatment', choices=tuple(PROFILES)[1:])
    for command in ('train', 'smoke'):
        action = modes.add_parser(command)
        action.add_argument('profile', choices=tuple(PROFILES))
        action.add_argument('--fusion', choices=('concat', 'spatial'), default='concat')
        action.add_argument('--device', default='0')
        action.add_argument('--weights', type=Path)
        if command == 'train':
            action.add_argument('--epochs', type=positive, default=10)
    for command in ('evaluate', 'benchmark'):
        action = modes.add_parser(command)
        action.add_argument('run', type=Path)
        action.add_argument('--device', default='0')
        if command == 'benchmark':
            action.add_argument('--repeats', type=positive, default=100)
    comparison = modes.add_parser('compare')
    comparison.add_argument('runs', nargs='+', type=Path)
    comparison.add_argument('--output', type=Path, required=True)
    comparison.add_argument('--adaptive-treatment', choices=tuple(PROFILES)[1:])
    args = parser.parse_args()

    try:
        if args.mode == 'list':
            if args.adaptive_treatment:
                variants = [(name, 'spatial') for name in ('a0', args.adaptive_treatment)]
            else:
                print('A2 queda pendiente de evidencia de inversión. La evaluación incluye inversión sintética.')
                variants = [(name, 'concat') for name in PROFILES]
            for name, fusion in variants:
                command = ['python', '-m', 'experiments.thermal_matrix', 'train', name, '--epochs',
                           str(args.epochs), '--device', args.device, '--fusion', fusion]
                print(shlex.join(command))
        elif args.mode in ('train', 'smoke'):
            run_thermal(train_args(args.profile, args.fusion, getattr(args, 'epochs', None), args.device, args.weights))
        elif args.mode in ('evaluate', 'benchmark'):
            folder = args.run.expanduser().resolve()
            completed_run(folder)
            destination = folder/(EVALUATION if args.mode == 'evaluate' else BENCHMARK)
            options = [f'--{args.mode}', str(folder/'weights/best.pt'), '--output',
                       str(destination), '--device', args.device]
            if args.mode == 'benchmark':
                options += ['--repeats', str(args.repeats)]
            run_thermal(options)
        else:
            compare([run.expanduser().resolve() for run in args.runs],
                    args.output.expanduser().resolve(), args.adaptive_treatment)
    except (OSError, ValueError, KeyError, StopIteration) as error:
        parser.error(str(error))
    except subprocess.CalledProcessError as error:
        sys.exit(error.returncode)


if __name__ == '__main__':
    main()
