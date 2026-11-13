"""Reserva video9 con manifiesto y verificación. Sin --execute solo inspecciona."""
import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

BASE = Path('/media/jhon/DATOS/UNAL/RGB_IR_RGBT3M_Dataset')
DATA = BASE / 'RGBT-3M'
DEST = BASE / 'holdout_video9'
GROUPS = ('rgb', 'ir', 'labels_all', 'labels_no_smoke')


def inventory():
    entries = []
    for split, expected in (('train', 532), ('test', 228)):
        names = None
        for group in GROUPS:
            ext = '.jpg' if group in ('rgb', 'ir') else '.txt'
            files = sorted((DATA / group / split).glob('video9_frame_*' + ext))
            assert len(files) == expected, (group, split, len(files))
            stems = {p.stem for p in files}
            if names is None:
                names = stems
            assert stems == names, (group, split, 'pares incompletos')
            entries.extend((p, DEST / group / p.name) for p in files)
    for name in ('video9_RGB.MP4', 'video9_T.mp4'):
        entries.append((BASE / 'videos' / name, DEST / 'videos' / name))
    assert len({dst for _, dst in entries}) == len(entries)
    for src, dst in entries:
        assert src.is_file() and src.stat().st_size >= 0, src
        assert not dst.exists(), dst
    # Solo reservar metadatos idénticos en ambas particiones.
    for group in GROUPS[2:]:
        assert (DATA / group / 'train/classes.txt').read_bytes() == (DATA / group / 'test/classes.txt').read_bytes()
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    assert not DEST.exists(), f'El destino ya existe: {DEST}'
    entries = inventory()
    print(f'Inventario validado: {len(entries)} movimientos, 760 pares y 2 videos.')
    if not args.execute:
        return
    DEST.mkdir()
    for group in (*GROUPS, 'videos'):
        (DEST / group).mkdir()
    # Persistir el plan antes del primer movimiento; permite recuperar una ejecución interrumpida.
    rows = []
    for src, dst in entries:
        stat = src.stat()
        rows.append((str(src.relative_to(BASE)), str(dst.relative_to(BASE)), stat.st_size, stat.st_ino))
    with (DEST / 'manifest.csv').open('x', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('original_path', 'reserved_path', 'bytes', 'inode_before_move'))
        writer.writerows(rows)
    for (src, dst), row in zip(entries, rows):
        # Mismo sistema de archivos: rename conserva datos e inode.
        assert src.stat().st_dev == dst.parent.stat().st_dev
        src.rename(dst)
        assert not src.exists() and dst.stat().st_size == row[2] and dst.stat().st_ino == row[3]
    for group in GROUPS[2:]:
        shutil.copy2(DATA / group / 'train/classes.txt', DEST / group / 'classes.txt')
    shutil.copy2(Path(__file__).with_name('HOLDOUT_VIDEO9.md'), DEST / 'README.md')
    assert not list(DATA.rglob('video9_*'))
    assert not list((BASE / 'videos').glob('video9_*'))
    reference = {p.stem for p in (DEST / 'rgb').glob('*.jpg')}
    assert len(reference) == 760
    for group in GROUPS:
        assert {p.stem for p in (DEST / group).glob('video9_frame_*')} == reference
    stats = {}
    for split, expected in (('train', 7322), ('test', 3138)):
        for group in GROUPS:
            ext = '*.jpg' if group in GROUPS[:2] else 'video*_frame_*.txt'
            count = len(list((DATA / group / split).glob(ext)))
            assert count == expected, (group, split, count)
            stats[f'{group}/{split}'] = count
    for group in GROUPS[2:]:
        counts = Counter()
        for path in (DEST / group).glob('video9_frame_*.txt'):
            for line in path.read_text().splitlines():
                if line.strip():
                    counts[line.split()[0]] += 1
        stats[f'holdout_objects/{group}'] = dict(counts)
    stats['holdout_pairs'] = 760
    stats['moves_verified'] = len(entries)
    stats['remaining_original_videos'] = len(list((BASE / 'videos').glob('*.[mM][pP]4')))
    with (DEST / 'verification.json').open('x') as handle:
        json.dump(stats, handle, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == '__main__':
    main()
