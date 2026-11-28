"""Generar curvas de entrenamiento y validación a partir de los CSV de corrida."""

import argparse
from collections import Counter
import csv
from math import isfinite
from pathlib import Path

from src.evaluate import METRICS as TRAIN_METRICS, TRAIN_METRICS_NAME


PROJECT_DIR = Path(__file__).resolve().parents[1]
LOSSES = ('box_loss', 'cls_loss', 'dfl_loss')
METRICS = (
    ('metrics/precision(B)', 'Precisión'),
    ('metrics/recall(B)', 'Recall'),
    ('metrics/mAP50(B)', 'mAP50'),
    ('metrics/mAP50-95(B)', 'mAP50–95'),
)
COLUMNS = ('epoch',) + tuple(f'{split}/{loss}' for split in ('train', 'val') for loss in LOSSES) + tuple(
    key for key, _ in METRICS
)


def read_history(path, columns=COLUMNS):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        reader.fieldnames = [name.strip() for name in (reader.fieldnames or [])]
        missing = set(columns) - set(reader.fieldnames)
        if missing:
            raise ValueError(f'{path}: faltan columnas {", ".join(sorted(missing))}')
        history = []
        for row in reader:
            try:
                values = {key: float(row[key]) for key in columns}
            except (TypeError, ValueError):
                continue
            if all(isfinite(value) for value in values.values()):
                history.append(values)
    return history


def discover_histories(runs):
    for variant_dir in sorted(runs.iterdir()) if runs.is_dir() else ():
        for path in sorted(variant_dir.glob('train_*/results.csv'), reverse=True):
            history = read_history(path)
            if history:
                yield path, history
                break


def render(histories, output):
    import matplotlib

    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    names = Counter(path.parent.parent.name for path, _ in histories)
    colors = ('#175995', '#b7481d', '#24784a', '#7542a8', '#aa3273')
    series = []
    for i, (path, history) in enumerate(histories):
        name = path.parent.parent.name
        label = f'{name} · {path.parent.name}' if names[name] > 1 else name
        train_path = path.with_name(TRAIN_METRICS_NAME)
        train_history = read_history(train_path, ('epoch', *TRAIN_METRICS)) if train_path.is_file() else []
        series.append((label, colors[i % len(colors)], history, train_history))

    def prepare_axis(ax, title):
        ax.set(title=title, xlabel='Época')
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(axis='y', alpha=0.22)
        ax.spines[['top', 'right']].set_visible(False)

    def plot_column(ax, history, column, color, style='-'):
        ax.plot([r['epoch'] for r in history], [r[column] for r in history],
                color=color, linestyle=style, linewidth=2, marker='o', markersize=2.5)

    output.mkdir(parents=True, exist_ok=True)
    handles = [Line2D([], [], color=color, linewidth=2, label=label) for label, color, _, _ in series]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.3))
    fig.suptitle('Pérdidas de entrenamiento y validación', x=0.06, ha='left', fontsize=16, fontweight='bold')
    styles = [Line2D([], [], color='#434b57', linewidth=2, linestyle=style, label=label)
              for style, label in (('-', 'Entrenamiento'), ('--', 'Validación'))]
    fig.legend(handles=handles + styles, loc='upper center', bbox_to_anchor=(0.5, 0.89),
               ncol=min(4, len(handles) + len(styles)), frameon=False)
    for ax, loss in zip(axes, LOSSES):
        for _, color, history, _ in series:
            plot_column(ax, history, f'train/{loss}', color)
            plot_column(ax, history, f'val/{loss}', color, '--')
        prepare_axis(ax, loss)
    fig.tight_layout(rect=(0.025, 0.02, 0.985, 0.74))
    loss_path = output / 'curvas_perdida.png'
    fig.savefig(loss_path, dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 6.7))
    has_train = any(train_history for _, _, _, train_history in series)
    title = 'Métricas de entrenamiento y validación' if has_train else 'Métricas de validación por época'
    fig.suptitle(title, x=0.07, ha='left', fontsize=16, fontweight='bold')
    fig.text(0.07, 0.915, 'El círculo marca el mejor mAP50–95 de validación.', color='#434b57', fontsize=10)
    metric_handles = handles + styles if has_train else handles
    fig.legend(handles=metric_handles, loc='upper center', bbox_to_anchor=(0.5, 0.90),
               ncol=min(4, len(metric_handles)), frameon=False)
    for ax, (key, title), train_key in zip(axes.flat, METRICS, TRAIN_METRICS):
        for _, color, history, train_history in series:
            if train_history:
                plot_column(ax, train_history, train_key, color)
            plot_column(ax, history, key, color, '--' if has_train else '-')
            if key == METRICS[-1][0]:
                best = max(history, key=lambda row: row[key])
                ax.scatter(best['epoch'], best[key], s=56, facecolor='white', edgecolor=color, zorder=3)
        prepare_axis(ax, title)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    fig.tight_layout(rect=(0.025, 0.015, 0.985, 0.81))
    val_path = output / 'curvas_validacion.png'
    fig.savefig(val_path, dpi=180)
    plt.close(fig)
    return loss_path, val_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv', type=Path, nargs='*', help='Archivos results.csv a comparar')
    parser.add_argument('--output-dir', type=Path, default=PROJECT_DIR / 'reports' / 'curvas')
    args = parser.parse_args()
    try:
        histories = [(path, read_history(path)) for path in args.csv] if args.csv else list(
            discover_histories(PROJECT_DIR / 'runs')
        )
        histories = [(path, history) for path, history in histories if history]
        if not histories:
            parser.error('No encontré archivos results.csv con épocas completas')
        for path in render(histories, args.output_dir):
            print(path.resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
