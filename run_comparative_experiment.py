#!/usr/bin/env python3
"""Train the baseline and augmented YOLO11 pothole experiments.

The augmented training split contains the original image plus one copy for each
of the following transformations: 90-degree clockwise rotation, Gaussian blur,
and balanced brightness adjustment. Validation and test images are never
augmented.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
SOURCE_DATA_ROOT = DATASET_ROOT / "original"
SOURCE_DATA_YAML = SOURCE_DATA_ROOT / "data.yaml"
AUGMENTED_ROOT = DATASET_ROOT / "augmented" / "balanced_offset"
AUGMENTED_DATA_YAML = AUGMENTED_ROOT / "data.yaml"
PAPER_BRIGHTNESS_ROOT = DATASET_ROOT / "augmented" / "brightness15"
PAPER_BRIGHTNESS_DATA_YAML = PAPER_BRIGHTNESS_ROOT / "data.yaml"
MIXED_ROTATION_ROOT = DATASET_ROOT / "augmented" / "mixed_rotation"
MIXED_ROTATION_DATA_YAML = MIXED_ROTATION_ROOT / "data.yaml"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        choices=("both", "baseline", "augmented"),
        default="both",
        help="Experiment to run (default: both, baseline first).",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device, e.g. 0; use cpu only for a test run.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Freeze the first N YOLO model layers. Use 23 for YOLO11n feature extraction (only Detect head trains).",
    )
    parser.add_argument("--project", type=Path, default=PROJECT_ROOT / "runs" / "comparative")
    parser.add_argument(
        "--augmentation-profile",
        choices=("balanced_offset", "paper_brightness15", "paper_mixed_rotation"),
        default="balanced_offset",
        help=(
            "Brightness variant for the augmented experiment: balanced_offset uses the original additive "
            "offset; paper_brightness15 changes only brightness; paper_mixed_rotation also samples "
            "mild/CW90/CCW90 rotation with documented 60/20/20 probabilities."
        ),
    )
    parser.add_argument(
        "--rebuild-augmented-dataset",
        action="store_true",
        help="Delete and recreate only the generated dataset for the selected augmentation profile.",
    )
    parser.add_argument("--iou-threshold", type=float, default=0.50, help="IoU threshold for mean matched IoU.")
    parser.add_argument("--confidence", type=float, default=0.25, help="Confidence used for mean matched IoU.")
    return parser.parse_args()


def load_source_config() -> dict[str, Any]:
    if not SOURCE_DATA_YAML.is_file():
        raise FileNotFoundError(f"Dataset config tidak ditemukan: {SOURCE_DATA_YAML}")
    with SOURCE_DATA_YAML.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict) or "names" not in data:
        raise ValueError("data.yaml harus memuat field 'names'.")
    return data


def image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)


def rotated_labels_90(label_path: Path, clockwise: bool = True) -> str:
    """Return YOLO labels for a 90-degree clockwise or counterclockwise rotation."""
    if not label_path.exists():
        return ""
    output: list[str] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number} bukan label deteksi YOLO 5-kolom.")
        class_id, x, y, width, height = values
        x, y, width, height = map(float, (x, y, width, height))
        if clockwise:
            # Clockwise: (x, y, w, h) -> (1-y, x, h, w).
            new_x, new_y = 1.0 - y, x
        else:
            # Counterclockwise: (x, y, w, h) -> (y, 1-x, h, w).
            new_x, new_y = y, 1.0 - x
        new_x = min(1.0, max(0.0, new_x))
        new_y = min(1.0, max(0.0, new_y))
        output.append(f"{class_id} {new_x:.6f} {new_y:.6f} {height:.6f} {width:.6f}")
    return "\n".join(output) + ("\n" if output else "")


def rotate_mild_with_labels(image: np.ndarray, label_path: Path, angle: float) -> tuple[np.ndarray, str]:
    """Rotate within a fixed canvas and transform YOLO boxes to enclosing axis-aligned boxes."""
    image_height, image_width = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((image_width / 2.0, image_height / 2.0), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        matrix,
        (image_width, image_height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(114, 114, 114),
    )
    output: list[str] = []
    for line_number, line in enumerate(label_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{label_path}:{line_number} bukan label deteksi YOLO 5-kolom.")
        class_id, x, y, width, height = values
        x, y, width, height = map(float, (x, y, width, height))
        x1, x2 = (x - width / 2) * image_width, (x + width / 2) * image_width
        y1, y2 = (y - height / 2) * image_height, (y + height / 2) * image_height
        corners = np.array([[x1, y1, 1], [x2, y1, 1], [x2, y2, 1], [x1, y2, 1]], dtype=np.float32)
        transformed = corners @ matrix.T
        new_x1 = float(np.clip(transformed[:, 0].min(), 0, image_width))
        new_y1 = float(np.clip(transformed[:, 1].min(), 0, image_height))
        new_x2 = float(np.clip(transformed[:, 0].max(), 0, image_width))
        new_y2 = float(np.clip(transformed[:, 1].max(), 0, image_height))
        new_width, new_height = new_x2 - new_x1, new_y2 - new_y1
        if new_width < 1.0 or new_height < 1.0:
            continue
        new_x = (new_x1 + new_x2) / (2 * image_width)
        new_y = (new_y1 + new_y2) / (2 * image_height)
        output.append(
            f"{class_id} {new_x:.6f} {new_y:.6f} "
            f"{new_width / image_width:.6f} {new_height / image_height:.6f}"
        )
    return rotated, "\n".join(output) + ("\n" if output else "")


def augmented_paths(profile: str) -> tuple[Path, Path]:
    if profile == "balanced_offset":
        return AUGMENTED_ROOT, AUGMENTED_DATA_YAML
    if profile == "paper_brightness15":
        return PAPER_BRIGHTNESS_ROOT, PAPER_BRIGHTNESS_DATA_YAML
    if profile == "paper_mixed_rotation":
        return MIXED_ROTATION_ROOT, MIXED_ROTATION_DATA_YAML
    raise ValueError(f"Profil augmentasi tidak dikenal: {profile}")


def brightness_description(profile: str) -> str:
    if profile == "balanced_offset":
        return "per-image additive offset sampled from {-30..-15, +15..+30}"
    if profile in {"paper_brightness15", "paper_mixed_rotation"}:
        return "per-image multiplicative factor sampled uniformly from [0.85, 1.15] (-15% to +15%)"
    raise ValueError(f"Profil augmentasi tidak dikenal: {profile}")


def augmentation_reference(profile: str) -> str:
    if profile == "balanced_offset":
        return "custom controlled augmentation profile"
    if profile == "paper_brightness15":
        return "https://doi.org/10.1007/s44163-025-00828-2"
    if profile == "paper_mixed_rotation":
        return (
            "rotation/brightness: https://doi.org/10.1007/s44163-025-00828-2; "
            "mild rotation/blur: https://doi.org/10.1038/s41598-026-64199-z; "
            "rotation probabilities are an explicit experimental assumption"
        )
    raise ValueError(f"Profil augmentasi tidak dikenal: {profile}")


def rotation_description(profile: str) -> str:
    if profile in {"balanced_offset", "paper_brightness15"}:
        return "90 degrees clockwise"
    if profile == "paper_mixed_rotation":
        return (
            "one rotation sampled per source image: 60% uniform[-15,+15] degrees, "
            "20% clockwise 90 degrees, 20% counterclockwise 90 degrees"
        )
    raise ValueError(f"Profil augmentasi tidak dikenal: {profile}")


def safe_rebuild_augmented_dataset(augmented_root: Path) -> None:
    resolved_root = augmented_root.resolve()
    allowed_roots = {
        AUGMENTED_ROOT.resolve(),
        PAPER_BRIGHTNESS_ROOT.resolve(),
        MIXED_ROTATION_ROOT.resolve(),
    }
    if resolved_root.parent != (DATASET_ROOT / "augmented").resolve() or resolved_root not in allowed_roots:
        raise RuntimeError(f"Refusing to remove unexpected directory: {resolved_root}")
    shutil.rmtree(resolved_root)


def prepare_augmented_dataset(rebuild: bool, seed: int, profile: str) -> Path:
    """Create an offline, train-only augmented dataset and its YAML config."""
    augmented_root, augmented_data_yaml = augmented_paths(profile)
    source_config = load_source_config()
    source_root = SOURCE_DATA_ROOT
    source_images = source_root / "train" / "images"
    source_labels = source_root / "train" / "labels"
    if not source_images.is_dir() or not source_labels.is_dir():
        raise FileNotFoundError(
            "Folder dataset/original/train/images atau dataset/original/train/labels tidak ditemukan."
        )

    if augmented_root.exists():
        if rebuild:
            print(f"Menghapus dataset augmented lama: {augmented_root}")
            safe_rebuild_augmented_dataset(augmented_root)
        elif not augmented_data_yaml.exists():
            raise FileExistsError(
                f"{augmented_root} sudah ada tetapi {augmented_data_yaml} tidak ada. "
                "Periksa folder tersebut atau jalankan dengan --rebuild-augmented-dataset."
            )
        else:
            print(f"Memakai dataset augmented yang sudah ada: {augmented_root}")
            return augmented_data_yaml

    destination_images = augmented_root / "train" / "images"
    destination_labels = augmented_root / "train" / "labels"
    destination_images.mkdir(parents=True, exist_ok=False)
    destination_labels.mkdir(parents=True, exist_ok=False)

    files = image_files(source_images)
    if not files:
        raise ValueError(f"Tidak ada citra train di {source_images}")

    # Kept separate from the training RNG so augmentation assignment is stable
    # whenever this dataset is rebuilt with the same --seed.
    rng = np.random.default_rng(seed)
    rotation_counts = {"mild_-15_to_+15": 0, "clockwise_90": 0, "counterclockwise_90": 0}
    mild_angles: list[float] = []

    for image_path in files:
        label_path = source_labels / f"{image_path.stem}.txt"
        if not label_path.exists():
            raise FileNotFoundError(f"Label tidak ditemukan untuk {image_path.name}: {label_path}")

        # Original samples are retained, then three additional variants are added.
        shutil.copy2(image_path, destination_images / image_path.name)
        shutil.copy2(label_path, destination_labels / label_path.name)

        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Gagal membaca citra: {image_path}")

        extension = image_path.suffix
        if profile == "paper_mixed_rotation":
            rotation_kind = str(rng.choice(("mild", "cw90", "ccw90"), p=(0.60, 0.20, 0.20)))
            if rotation_kind == "mild":
                angle = float(rng.uniform(-15.0, 15.0))
                rotated_image, rotation_labels = rotate_mild_with_labels(image, label_path, angle)
                rotation_suffix = "rot_mild"
                rotation_counts["mild_-15_to_+15"] += 1
                mild_angles.append(angle)
            elif rotation_kind == "cw90":
                rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
                rotation_labels = rotated_labels_90(label_path, clockwise=True)
                rotation_suffix = "rot_cw90"
                rotation_counts["clockwise_90"] += 1
            else:
                rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
                rotation_labels = rotated_labels_90(label_path, clockwise=False)
                rotation_suffix = "rot_ccw90"
                rotation_counts["counterclockwise_90"] += 1
        else:
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            rotation_labels = rotated_labels_90(label_path, clockwise=True)
            rotation_suffix = "rot90"
            rotation_counts["clockwise_90"] += 1
        cv2.imwrite(str(destination_images / f"{image_path.stem}__{rotation_suffix}{extension}"), rotated_image)
        (destination_labels / f"{image_path.stem}__{rotation_suffix}.txt").write_text(
            rotation_labels, encoding="utf-8"
        )

        blur_size = int(rng.choice((3, 5)))
        cv2.imwrite(
            str(destination_images / f"{image_path.stem}__blur{extension}"),
            cv2.GaussianBlur(image, (blur_size, blur_size), 0),
        )
        shutil.copy2(label_path, destination_labels / f"{image_path.stem}__blur.txt")

        if profile == "balanced_offset":
            # One balanced copy per original: darker or brighter by 15--30
            # levels. Clipping ensures a negative offset truly darkens pixels.
            brightness_offset = int(rng.choice((-1, 1)) * rng.integers(15, 31))
            brightness_image = np.clip(image.astype(np.int16) + brightness_offset, 0, 255).astype(np.uint8)
        elif profile in {"paper_brightness15", "paper_mixed_rotation"}:
            # Paper-aligned brightness percentage: -15% to +15%.
            brightness_factor = float(rng.uniform(0.85, 1.15))
            brightness_image = np.clip(image.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
        else:
            raise ValueError(f"Profil augmentasi tidak dikenal: {profile}")
        cv2.imwrite(
            str(destination_images / f"{image_path.stem}__brightness{extension}"),
            brightness_image,
        )
        shutil.copy2(label_path, destination_labels / f"{image_path.stem}__brightness.txt")

    augmented_config = {
        "train": "train/images",
        # Validation and test remain the original, untouched splits.
        "val": Path("..", "..", "original", "valid", "images").as_posix(),
        "test": Path("..", "..", "original", "test", "images").as_posix(),
        "nc": source_config.get("nc", len(source_config["names"])),
        "names": source_config["names"],
    }
    with augmented_data_yaml.open("w", encoding="utf-8") as file:
        yaml.safe_dump(augmented_config, file, sort_keys=False, allow_unicode=True)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_train_images": len(files),
        "augmented_train_images": len(files) * 4,
        "augmentation_profile": profile,
        "augmentation_reference": augmentation_reference(profile),
        "transformations": {
            "rotation": rotation_description(profile),
            "rotation_realized_counts": rotation_counts,
            "mild_rotation_realized_range_degrees": (
                [min(mild_angles), max(mild_angles)] if mild_angles else None
            ),
            "blur": "GaussianBlur kernel sampled per image from {(3,3), (5,5)}, sigma=0",
            "brightness": brightness_description(profile),
        },
        "augmentation_seed": seed,
        "validation_and_test": "original, unmodified",
    }
    (augmented_root / "augmentation_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"Dataset augmented siap ({profile}): {len(files)} -> {len(files) * 4} citra train; "
        f"brightness={brightness_description(profile)}"
    )
    return augmented_data_yaml


def training_kwargs(args: argparse.Namespace, data_yaml: Path, name: str) -> dict[str, Any]:
    """Keep every setting identical, and disable untested online augmentations."""
    return {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "device": args.device,
        "workers": args.workers,
        "optimizer": "auto",
        "patience": 0,  # run all 100 protocol epochs; do not early-stop one experiment only
        "save": True,  # last.pt is refreshed every epoch; callback copies the best validation-F1 epoch
        "seed": args.seed,
        "deterministic": True,
        "freeze": args.freeze if args.freeze > 0 else None,
        "plots": True,
        "project": str(args.project),
        "name": name,
        # The only train-set augmentations in this protocol are the three offline variants.
        "hsv_h": 0.0,
        "hsv_s": 0.0,
        "hsv_v": 0.0,
        "degrees": 0.0,
        "translate": 0.0,
        "scale": 0.0,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.0,
        "mosaic": 0.0,
        "mixup": 0.0,
        "copy_paste": 0.0,
        "erasing": 0.0,
    }


def training_strategy(args: argparse.Namespace) -> str:
    if args.freeze == 23:
        return "feature extraction: YOLO11n layers 0-22 frozen; Detect head layer 23 trainable"
    if args.freeze > 0:
        return f"partial fine-tuning: first {args.freeze} YOLO model layers frozen"
    return "full fine-tuning: no YOLO model layers frozen"


def save_best_f1_checkpoint(trainer: Any) -> None:
    """Copy the current checkpoint when its validation F1 is the best so far.

    Ultralytics' built-in best.pt uses its fitness/mAP criterion.  This callback
    runs after each epoch's last.pt has been written and maintains best_f1.pt
    instead, without retaining 100 full epoch checkpoints on disk.
    """
    precision = trainer.metrics.get("metrics/precision(B)")
    recall = trainer.metrics.get("metrics/recall(B)")
    if precision is None or recall is None:
        return
    precision, recall = float(precision), float(recall)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    previous_best = getattr(trainer, "_best_validation_f1", float("-inf"))
    if f1 <= previous_best:
        return

    trainer._best_validation_f1 = f1
    selected_checkpoint = trainer.wdir / "best_f1.pt"
    shutil.copy2(trainer.last, selected_checkpoint)
    selection = {
        "selection_metric": "validation F1",
        "epoch": trainer.epoch + 1,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "checkpoint": str(selected_checkpoint.resolve()),
    }
    (trainer.save_dir / "best_f1_validation.json").write_text(
        json.dumps(selection, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Checkpoint F1 validation terbaik: epoch {trainer.epoch + 1}, F1={f1:.4f}")


def yolo_to_xyxy(label_path: Path, image_height: int, image_width: int) -> tuple[np.ndarray, np.ndarray]:
    boxes: list[list[float]] = []
    classes: list[int] = []
    if not label_path.exists():
        return np.empty((0, 4), dtype=float), np.empty((0,), dtype=int)
    for line in label_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        class_id, x, y, width, height = line.split()
        x, y, width, height = map(float, (x, y, width, height))
        x1 = (x - width / 2) * image_width
        y1 = (y - height / 2) * image_height
        x2 = (x + width / 2) * image_width
        y2 = (y + height / 2) * image_height
        boxes.append([x1, y1, x2, y2])
        classes.append(int(float(class_id)))
    return np.asarray(boxes, dtype=float).reshape(-1, 4), np.asarray(classes, dtype=int)


def box_iou(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    if not len(boxes):
        return np.empty((0,), dtype=float)
    intersection_x1 = np.maximum(box[0], boxes[:, 0])
    intersection_y1 = np.maximum(box[1], boxes[:, 1])
    intersection_x2 = np.minimum(box[2], boxes[:, 2])
    intersection_y2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(0, intersection_x2 - intersection_x1) * np.maximum(0, intersection_y2 - intersection_y1)
    area_box = np.maximum(0, box[2] - box[0]) * np.maximum(0, box[3] - box[1])
    area_boxes = np.maximum(0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0, boxes[:, 3] - boxes[:, 1])
    return intersection / np.maximum(area_box + area_boxes - intersection, 1e-9)


def mean_matched_iou(model: YOLO, test_images: Path, args: argparse.Namespace) -> float | None:
    """Mean IoU of greedily matched test detections (IoU >= threshold)."""
    matched_ious: list[float] = []
    for prediction in model.predict(
        source=str(test_images),
        conf=args.confidence,
        iou=0.7,
        stream=True,
        verbose=False,
        device=args.device,
        imgsz=args.imgsz,
    ):
        image_path = Path(prediction.path)
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        height, width = prediction.orig_shape
        ground_truth_boxes, ground_truth_classes = yolo_to_xyxy(label_path, height, width)
        if prediction.boxes is None or len(prediction.boxes) == 0 or len(ground_truth_boxes) == 0:
            continue

        prediction_boxes = prediction.boxes.xyxy.cpu().numpy()
        prediction_classes = prediction.boxes.cls.cpu().numpy().astype(int)
        confidences = prediction.boxes.conf.cpu().numpy()
        unmatched = np.ones(len(ground_truth_boxes), dtype=bool)
        for index in np.argsort(-confidences):
            eligible = np.where(unmatched & (ground_truth_classes == prediction_classes[index]))[0]
            if not len(eligible):
                continue
            ious = box_iou(prediction_boxes[index], ground_truth_boxes[eligible])
            best_position = int(np.argmax(ious))
            best_iou = float(ious[best_position])
            if best_iou >= args.iou_threshold:
                unmatched[eligible[best_position]] = False
                matched_ious.append(best_iou)
    return float(np.mean(matched_ious)) if matched_ious else None


def run_experiment(
    name: str, data_yaml: Path, args: argparse.Namespace, test_images: Path | None = None
) -> dict[str, Any]:
    print(f"\n{'=' * 72}\nMemulai {name} menggunakan {data_yaml}\n{'=' * 72}")
    model = YOLO(args.model)  # New instance: both experiments start from identical pretrained weights.
    model.add_callback("on_model_save", save_best_f1_checkpoint)
    model.train(**training_kwargs(args, data_yaml, name))
    best_model = (model.trainer.wdir / "best_f1.pt").resolve()
    selection_path = model.trainer.save_dir / "best_f1_validation.json"
    if not best_model.is_file() or not selection_path.is_file():
        raise FileNotFoundError("best_f1.pt tidak terbentuk; periksa metrik validation pada log training.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    print(
        f"Model terpilih {name}: {best_model} "
        f"(epoch {selection['epoch']}, validation F1={selection['f1']:.4f})"
    )

    evaluator = YOLO(str(best_model))
    metrics = evaluator.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=True,
        project=str(args.project / "test_evaluations"),
        name=name,
    )
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    if test_images is None:
        test_images = SOURCE_DATA_ROOT / "test" / "images"

    return {
        "experiment": name,
        "selected_model": str(best_model),
        "train_run_dir": str(model.trainer.save_dir.resolve()),
        "selection_metric": selection["selection_metric"],
        "selected_epoch": selection["epoch"],
        "validation_precision": selection["precision"],
        "validation_recall": selection["recall"],
        "validation_f1": selection["f1"],
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_matched_iou": mean_matched_iou(evaluator, test_images, args),
        "matched_iou_threshold": args.iou_threshold,
        "matched_iou_confidence": args.confidence,
    }


def write_summary(results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    args.project.mkdir(parents=True, exist_ok=True)
    json_path = args.project / "comparison_summary.json"
    csv_path = args.project / "comparison_summary.csv"
    payload = {
        "protocol": {
            "model": args.model,
            "epochs": args.epochs,
            "image_size": args.imgsz,
            "batch_size": args.batch,
            "optimizer": "auto",
            "seed": args.seed,
            "training_strategy": training_strategy(args),
            "frozen_model_layers": args.freeze,
            "checkpoint_selection": "maximum F1 on the original validation split",
            "augmentation_profile": args.augmentation_profile,
            "augmentation_reference": augmentation_reference(args.augmentation_profile),
            "offline_augmentations": [
                rotation_description(args.augmentation_profile),
                "Gaussian blur kernel sampled from 3x3 or 5x5",
                brightness_description(args.augmentation_profile),
            ],
            "validation_and_test": "original, unmodified",
        },
        "results": results,
    }
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nRingkasan komparasi: {csv_path}\nDetail JSON: {json_path}")
    for result in results:
        mean_iou = result["mean_matched_iou"]
        mean_iou_text = "N/A" if mean_iou is None else f"{mean_iou:.4f}"
        print(
            f"{result['experiment']}: P={result['precision']:.4f}, R={result['recall']:.4f}, "
            f"F1={result['f1']:.4f}, mean IoU={mean_iou_text} "
            f"(selected epoch {result['selected_epoch']}, validation F1={result['validation_f1']:.4f})"
        )


def main() -> None:
    args = parse_args()
    if args.device.lower() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Aktifkan environment GPU atau jalankan --device cpu untuk uji singkat.")
    load_source_config()
    augmented_yaml: Path | None = None
    if args.only in ("both", "augmented"):
        augmented_yaml = prepare_augmented_dataset(
            args.rebuild_augmented_dataset,
            args.seed,
            args.augmentation_profile,
        )

    results: list[dict[str, Any]] = []
    if args.only in ("both", "baseline"):
        results.append(run_experiment("baseline", SOURCE_DATA_YAML, args))
    if args.only in ("both", "augmented"):
        assert augmented_yaml is not None
        augmented_names = {
            "balanced_offset": "augmented",
            "paper_brightness15": "augmented_brightness15",
            "paper_mixed_rotation": "augmented_mixed_rotation",
        }
        augmented_name = augmented_names[args.augmentation_profile]
        results.append(run_experiment(augmented_name, augmented_yaml, args))
    write_summary(results, args)


if __name__ == "__main__":
    main()
