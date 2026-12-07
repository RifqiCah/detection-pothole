"""Evaluate the three checkpoints on the same original and mixed test sets."""
import argparse
import json
from pathlib import Path
from ultralytics import YOLO
from run_comparative_experiment import PROJECT_ROOT, SOURCE_DATA_YAML, SOURCE_DATA_ROOT, mean_matched_iou
from run_all_splits_experiment import DEST


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--third-model', type=Path, required=True)
    parser.add_argument('--device', default='0')
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--confidence', type=float, default=0.25)
    parser.add_argument('--iou-threshold', type=float, default=0.5)
    args = parser.parse_args()
    checkpoints = {
        'baseline': PROJECT_ROOT / 'runs/detect/runs/comparative_f1/baseline_job/baseline/weights/best_f1.pt',
        'augmented_train': PROJECT_ROOT / 'runs/detect/runs/comparative_mixed_rotation/augmented_job/augmented_mixed_rotation/weights/best_f1.pt',
        'all_splits_grouped': args.third_model,
    }
    datasets = {'original': (SOURCE_DATA_YAML, SOURCE_DATA_ROOT / 'test/images'),
                'mixed': (DEST / 'data.yaml', DEST / 'test/images')}
    out = []
    for name, checkpoint in checkpoints.items():
        model = YOLO(str(checkpoint))
        for dataset, (data, images) in datasets.items():
            metrics = model.val(data=str(data), split='test', device=args.device, imgsz=args.imgsz,
                                batch=16, workers=0, plots=False,
                                project=str(PROJECT_ROOT / 'runs/all_splits_grouped/common_test'),
                                name=f'{name}_{dataset}')
            p, r = float(metrics.box.mp), float(metrics.box.mr)
            out.append({'model': name, 'dataset': dataset, 'checkpoint': str(checkpoint.resolve()),
                        'precision': p, 'recall': r, 'f1': 2*p*r/(p+r) if p+r else 0,
                        'map50': float(metrics.box.map50), 'map50_95': float(metrics.box.map),
                        'mean_matched_iou': mean_matched_iou(model, images, args)})
    output = PROJECT_ROOT / 'runs/all_splits_grouped/common_test_summary.json'
    output.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(f'Ringkasan: {output}')


if __name__ == '__main__':
    main()
