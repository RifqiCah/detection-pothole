#!/usr/bin/env python3
"""Prepare and run the experiment with augmentation in every split.

Original split membership is preserved: every source and all its derivatives
stay together. This is equivalent to augmenting before a group-aware split
using the existing assignments, and avoids sharing a source across splits.
"""
import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

from run_comparative_experiment import (
    PROJECT_ROOT, SOURCE_DATA_ROOT, image_files, load_source_config,
    rotated_labels_90, rotate_mild_with_labels, run_experiment, training_strategy,
)

DEST = PROJECT_ROOT / 'dataset' / 'augmented' / 'all_splits_grouped'


def prepare(seed: int) -> Path:
    if DEST.exists():
        raise FileExistsError(f'{DEST} sudah ada. Gunakan folder baru atau pindahkan hasil lama secara manual.')
    config = load_source_config()
    sources = []
    seen = set()
    for split in ('train', 'valid', 'test'):
        for image in image_files(SOURCE_DATA_ROOT / split / 'images'):
            label = SOURCE_DATA_ROOT / split / 'labels' / (image.stem + '.txt')
            if not label.is_file():
                raise FileNotFoundError(f'Label tidak ditemukan: {label}')
            if image.stem in seen:
                raise ValueError(f'Nama sumber duplikat antar split: {image.stem}')
            seen.add(image.stem)
            sources.append((split, image, label))
    if not sources:
        raise ValueError('Tidak ada gambar sumber.')
    rng = np.random.default_rng(seed)
    counts = {split: 0 for split in ('train', 'valid', 'test')}
    records = []
    for split, image_path, label in sources:
        images = DEST / split / 'images'
        labels = DEST / split / 'labels'
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        shutil.copy2(image_path, images / image_path.name)
        shutil.copy2(label, labels / label.name)
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f'Gagal membaca {image_path}')
        rotation_kind = str(rng.choice(("mild", "cw90", "ccw90"), p=(0.60, 0.20, 0.20)))
        angle = None
        if rotation_kind == "mild":
            angle = float(rng.uniform(-15.0, 15.0))
            rotated, rotation_labels = rotate_mild_with_labels(image, label, angle)
        else:
            clockwise = rotation_kind == "cw90"
            rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE if clockwise else cv2.ROTATE_90_COUNTERCLOCKWISE)
            rotation_labels = rotated_labels_90(label, clockwise=clockwise)
        kernel = int(rng.choice((3, 5)))
        factor = float(rng.uniform(0.85, 1.15))
        variants = {
            'rotation': rotated,
            'blur': cv2.GaussianBlur(image, (kernel, kernel), 0),
            'brightness': np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8),
        }
        for kind, output in variants.items():
            name = f'{image_path.stem}__{kind}'
            if not cv2.imwrite(str(images / (name + image_path.suffix)), output):
                raise IOError(f'Gagal menyimpan {name}')
            if kind == 'rotation':
                (labels / (name + '.txt')).write_text(rotation_labels, encoding='utf-8')
            else:
                shutil.copy2(label, labels / (name + '.txt'))
        counts[split] += 1
        records.append({'source': str(image_path.relative_to(SOURCE_DATA_ROOT)), 'split': split,
                        'rotation_kind': rotation_kind, 'rotation_angle': angle,
                        'blur_kernel': kernel, 'brightness_factor': factor})
    data = {'path': str(DEST.resolve()), 'train': 'train/images', 'val': 'valid/images',
            'test': 'test/images', 'nc': config.get('nc', len(config['names'])), 'names': config['names']}
    (DEST / 'data.yaml').write_text(yaml.safe_dump(data, sort_keys=False), encoding='utf-8')
    manifest = {'seed': seed, 'split_method': 'existing original split membership; all derivatives grouped by source',
                'source_counts': counts, 'output_counts': {k: v * 4 for k, v in counts.items()},
                'variants': ['original', 'mixed rotation: mild 60%, clockwise 90 20%, counterclockwise 90 20%',
                             'Gaussian blur 3x3 or 5x5', 'brightness factor 0.85..1.15'], 'sources': records}
    (DEST / 'augmentation_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Jumlah sumber:', counts, '; jumlah gambar setelah augmentasi:', manifest['output_counts'])
    return DEST / 'data.yaml'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--model', default='yolo11n.pt')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--device', default='0')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--freeze', type=int, default=0)
    p.add_argument('--project', type=Path, default=PROJECT_ROOT / 'runs' / 'all_splits_grouped')
    p.add_argument('--iou-threshold', type=float, default=0.50)
    p.add_argument('--confidence', type=float, default=0.25)
    args = p.parse_args()
    data_yaml = DEST / 'data.yaml'
    if not data_yaml.is_file():
        data_yaml = prepare(args.seed)
    else:
        manifest = json.loads((DEST / 'augmentation_manifest.json').read_text(encoding='utf-8'))
        if manifest['seed'] != args.seed:
            raise ValueError('Seed dataset yang sudah ada berbeda; gunakan seed semula atau pindahkan dataset lama.')
        print(f'Menggunakan dataset yang sudah ada: {DEST}')
    if args.prepare_only:
        return
    result = run_experiment('all_splits_grouped', data_yaml, args, DEST / 'test' / 'images')
    args.project.mkdir(parents=True, exist_ok=True)
    payload = {'protocol': {'seed': args.seed, 'epochs': args.epochs, 'imgsz': args.imgsz,
                            'batch': args.batch, 'training_strategy': training_strategy(args),
                            'checkpoint_selection': 'maximum validation F1 on mixed original and augmented validation',
                            'test': 'mixed original and augmented test, grouped by source'}, 'results': [result]}
    summary = args.project / 'comparison_summary.json'
    summary.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
    print(f'Ringkasan: {summary}')


if __name__ == '__main__':
    main()
