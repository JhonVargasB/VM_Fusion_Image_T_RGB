"""Guardar y comparar las métricas de validación de las corridas terminadas."""

import argparse
import csv
import json
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
SUMMARY_NAME = 'validation_summary.json'
TRAIN_METRICS_NAME = 'train_metrics.csv'
METRICS = ('precision', 'recall', 'map50', 'map50_95')
CLASS_METRICS = ('precision', 'recall', 'ap50', 'ap50_95')


def append_training_metrics(run, epoch, validator, elapsed_seconds):
    row = {
        'epoch': epoch,
        'images': validator.seen,
        'evaluation_seconds': round(elapsed_seconds, 3),
        **dict(zip(METRICS, map(float, validator.metrics.mean_results()))),
    }
    path = run / TRAIN_METRICS_NAME
    new_file = not path.exists()
    with path.open('a', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return row


def save_validation_summary(trainer, elapsed_seconds):
    """Serializar la evaluación final de best.pt hecha por el validador multimodal."""
    if not trainer.best.is_file():
        raise RuntimeError('La corrida terminó sin un checkpoint best.pt para validar')
    with trainer.csv.open(newline='', encoding='utf-8') as stream:
        epochs = list(csv.DictReader(stream))
    if not epochs:
        raise RuntimeError('La corrida terminó sin métricas por época')

    metrics = trainer.validator.metrics
    evaluated = {int(class_id): i for i, class_id in enumerate(metrics.ap_class_index)}
    class_rows = []
    for class_id, name in metrics.names.items():
        index = evaluated.get(class_id)
        values = [None] * len(CLASS_METRICS) if index is None else map(float, metrics.class_result(index))
        class_rows.append({
            'class_id': class_id,
            'class_name': name,
            'images': int(metrics.nt_per_image[class_id]),
            'instances': int(metrics.nt_per_class[class_id]),
            **dict(zip(CLASS_METRICS, values)),
            'f1': None if index is None else float(metrics.box.f1[index]),
        })

    summary = {
        'variant': trainer.report['variant'],
        'run': trainer.save_dir.name,
        'split': 'val',
        'videos': trainer.manifest['val_videos'],
        'images': trainer.validator.seen,
        'dataset_fingerprint': trainer.report['dataset_fingerprint'],
        'checkpoint': str(trainer.best.relative_to(trainer.save_dir)),
        'epochs_completed': len(epochs),
        'epochs_elapsed_seconds': float(epochs[-1]['time']),
        'total_time_seconds': round(elapsed_seconds, 3),
        'global_metrics': dict(zip(METRICS, map(float, metrics.mean_results()))),
        'classes': class_rows,
    }
    path = trainer.save_dir / SUMMARY_NAME
    path.write_text(json.dumps(summary, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return path


def write_table(path, fields, rows):
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def compare_runs(runs, reports, *, summaries=None):
    run_rows, class_rows = [], []
    paths = runs.glob(f'*/*/{SUMMARY_NAME}') if summaries is None else summaries
    for path in sorted(paths):
        summary = json.loads(path.read_text(encoding='utf-8'))
        identity = {key: summary[key] for key in ('variant', 'run', 'split', 'dataset_fingerprint')}
        run_rows.append({
            **identity,
            'val_images': summary['images'],
            'epochs_completed': summary['epochs_completed'],
            'epochs_elapsed_seconds': summary['epochs_elapsed_seconds'],
            'total_time_seconds': summary['total_time_seconds'],
            **summary['global_metrics'],
        })
        class_rows.extend({**identity, **row} for row in summary['classes'])
    if not run_rows:
        print(f'Todavía no hay corridas completas con validación guardada en {runs}.')
        return

    reports.mkdir(parents=True, exist_ok=True)
    comparison = reports / 'validation_comparison.csv'
    per_class = reports / 'validation_by_class.csv'
    write_table(comparison, run_rows[0].keys(), run_rows)
    write_table(per_class, class_rows[0].keys(), class_rows)
    print('Modelo | Corrida | Épocas | Tiempo total (min) | Precisión | Recall | mAP50 | mAP50–95')
    for row in run_rows:
        values = ' | '.join(f'{row[key]:.2%}' for key in METRICS)
        print(f"{row['variant']} | {row['run']} | {row['epochs_completed']} | "
              f"{row['total_time_seconds'] / 60:.2f} | {values}")
    print(f'Comparación global: {comparison}\nMétricas por clase: {per_class}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, default=PROJECT_DIR / 'runs')
    parser.add_argument('--reports', type=Path, default=PROJECT_DIR / 'reports')
    args = parser.parse_args()
    compare_runs(args.runs, args.reports)


if __name__ == '__main__':
    main()
