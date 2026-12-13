"""Inspect Roboflow multi-label pallet damage dataset without training.

Usage: python inspect_dataset.py --data data
Requires pandas. Set --data to the extracted dataset directory.
"""
import argparse
from pathlib import Path
import pandas as pd

SPLITS = ('train', 'valid', 'test')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp'}


def source_id(filename: str) -> str:
    # Roboflow generated filename pattern: original_name.rf.HASH.jpg
    return pd.Series([filename]).str.replace(
        r'\.rf\.[^.]+(?=\.[^.]+$)', '', regex=True
    ).iloc[0]


def find_annotation(data_root: Path, split: str) -> Path | None:
    choices = [p for p in data_root.rglob('_classes.csv') if p.parent.name.lower() == split]
    if not choices:
        return None
    choices.sort(key=lambda p: (len(p.parts), str(p)))
    if len(choices) > 1:
        print(f"WARNING: multiple CSVs for {split}; using {choices[0]}")
    return choices[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data', help='Extracted dataset root; nested folders are supported')
    args = parser.parse_args()
    root = Path(args.data).expanduser().resolve()
    if not root.is_dir():
        raise SystemExit(f'Dataset folder does not exist: {root}')

    source_sets = {}
    print('Dataset root:', root)
    for split in SPLITS:
        csv_path = find_annotation(root, split)
        if csv_path is None:
            print(f'\n{split.upper()}: _classes.csv NOT FOUND')
            continue
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if 'filename' not in df.columns:
            print(f'\n{split.upper()}: no filename column at {csv_path}')
            continue
        labels = [c for c in df.columns if c != 'filename']
        for c in labels:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        image_dir = csv_path.parent
        missing = df.loc[~df['filename'].astype(str).map(lambda f: (image_dir / f).is_file()), 'filename']
        source_series = df['filename'].astype(str).map(source_id)
        source_sets[split] = set(source_series)
        print(f'\n{split.upper()}')
        print('CSV:', csv_path)
        print('Rows:', len(df))
        print('Unique filenames:', df['filename'].nunique())
        print('Distinct source IDs:', source_series.nunique())
        print('Missing image files:', len(missing))
        if len(missing):
            print('First missing examples:', missing.head(3).tolist())
        print('Per-class positive label counts:')
        print(df[labels].sum().sort_values(ascending=False).to_string())
        print('Positive labels per image:', df[labels].sum(axis=1).value_counts().sort_index().to_dict())
        if df[labels].isna().any().any() or not df[labels].fillna(0).isin([0, 1]).all().all():
            print('WARNING: labels contain missing or non-binary entries')
        damaged = ['Exposed nail', 'Missing foot', 'Missing front board', 'White wood damage']
        if 'Good' in labels and all(c in labels for c in damaged):
            conflict = df['Good'].eq(1) & df[damaged].eq(1).any(axis=1)
            good_only = df['Good'].eq(1) & ~df[damaged].eq(1).any(axis=1)
            damaged_any = df[damaged].eq(1).any(axis=1)
            ambiguous = ~(good_only | damaged_any)
            print('Provisional condition groups (rows):',
                  {'good_without_defect': int(good_only.sum()),
                   'explicit_defect': int(damaged_any.sum()),
                   'needs_review': int(ambiguous.sum()),
                   'conflict_good_and_defect': int(conflict.sum())})
            print('NOTE: Counts above are provisional; visually audit labels before training.')

    print('\nSOURCE-ID OVERLAP BETWEEN SPLITS')
    split_names = list(source_sets)
    for i, a in enumerate(split_names):
        for b in split_names[i + 1:]:
            overlap = source_sets[a] & source_sets[b]
            print(f'{a} vs {b}: {len(overlap)} source IDs in common')
            if overlap:
                print('  Examples:', sorted(overlap)[:3])
    print('\nNOTE: Zero filename overlap does not rule out near-duplicate photos of the same pallet.')


if __name__ == '__main__':
    main()
