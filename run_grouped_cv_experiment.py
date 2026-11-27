#!/usr/bin/env python3
"""Run leakage-reduced grouped 3-fold CV for baseline and RGB augmentation.

The grouping is deliberately conservative because original capture provenance
is unavailable.  Known video prefixes remain intact, all ``frame_*`` images
remain one group, and WhatsApp images from the same capture date remain one
group.  This is a leakage-reduction protocol, not proof of source-independent
evaluation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import shutil
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

import run_comparative_experiment as comparative


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_AWARE_ROOT = PROJECT_ROOT / "dataset_source_aware"
ALL_IMAGES = SOURCE_AWARE_ROOT / "all" / "images"
ALL_LABELS = SOURCE_AWARE_ROOT / "all" / "labels"
SOURCE_MANIFEST = SOURCE_AWARE_ROOT / "audit" / "source_manifest.csv"
FOLDS_ROOT = SOURCE_AWARE_ROOT / "folds"
VARIANT_CACHE = SOURCE_AWARE_ROOT / "cv_rgb_variant_cache"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "grouped_cv_baseline_rgb"
DESIGN_VERSION = 1
METHODS = ("baseline", "rgb")
FOLD_NUMBERS = (1, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHODS,
        default=list(METHODS),
        help="Methods to run sequentially (default: baseline and rgb).",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        type=int,
        choices=FOLD_NUMBERS,
        default=list(FOLD_NUMBERS),
        help="Fold numbers to run (default: 1 2 3).",
    )
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--freeze", type=int, default=0)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Create and validate fold files and RGB cache without training.",
    )
    parser.add_argument(
        "--rebuild-cv-data",
        action="store_true",
        help="Recreate only generated fold metadata and the RGB variant cache.",
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Retrain method/fold pairs already present in the progress summary.",
    )
    return parser.parse_args()


def read_source_manifest() -> list[dict[str, Any]]:
    if not SOURCE_MANIFEST.is_file():
        raise FileNotFoundError(
            f"Source manifest tidak ditemukan: {SOURCE_MANIFEST}. "
            "Jalankan prepare_source_aware_dataset.py terlebih dahulu."
        )
    rows: list[dict[str, Any]] = []
    with SOURCE_MANIFEST.open("r", newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            row["object_count"] = int(row["object_count"])
            rows.append(row)
    if len(rows) != 141:
        raise ValueError(f"Manifest seharusnya memuat 141 gambar, ditemukan {len(rows)}.")
    if sum(int(row["object_count"]) for row in rows) != 332:
        raise ValueError("Jumlah objek pada source manifest bukan 332.")
    for row in rows:
        image_path = ALL_IMAGES / str(row["image_name"])
        label_path = ALL_LABELS / str(row["label_name"])
        if not image_path.is_file() or not label_path.is_file():
            raise FileNotFoundError(f"Source-aware image/label tidak lengkap: {row['image_name']}")
    return rows


def group_statistics(rows: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    stats: defaultdict[str, dict[str, int]] = defaultdict(lambda: {"images": 0, "objects": 0})
    for row in rows:
        group = str(row["provisional_source_group"])
        stats[group]["images"] += 1
        stats[group]["objects"] += int(row["object_count"])
    return dict(stats)


def assign_groups(stats: dict[str, dict[str, int]]) -> dict[str, int]:
    """Exhaustively find the least-imbalanced assignment without splitting groups."""
    groups = sorted(stats)
    if len(groups) < 3:
        raise ValueError("Grouped 3-fold membutuhkan sedikitnya tiga source group.")
    total_images = sum(stats[group]["images"] for group in groups)
    total_objects = sum(stats[group]["objects"] for group in groups)
    target_images = total_images / 3
    target_objects = total_objects / 3
    best: tuple[float, tuple[int, ...]] | None = None

    for assignment in itertools.product(range(3), repeat=len(groups)):
        if set(assignment) != {0, 1, 2}:
            continue
        fold_stats = [[0, 0] for _ in range(3)]
        for group, fold_index in zip(groups, assignment):
            fold_stats[fold_index][0] += stats[group]["images"]
            fold_stats[fold_index][1] += stats[group]["objects"]
        score = sum(
            ((images - target_images) / target_images) ** 2
            + ((objects - target_objects) / target_objects) ** 2
            for images, objects in fold_stats
        )
        candidate = (score, assignment)
        if best is None or candidate < best:
            best = candidate
    assert best is not None

    provisional = {group: fold for group, fold in zip(groups, best[1])}
    totals: dict[int, tuple[int, int, str]] = {}
    for fold_index in range(3):
        members = sorted(group for group, fold in provisional.items() if fold == fold_index)
        totals[fold_index] = (
            sum(stats[group]["images"] for group in members),
            sum(stats[group]["objects"] for group in members),
            ",".join(members),
        )
    # Canonical numbering: largest validation fold is fold 1.  This removes
    # arbitrary label permutations from the exhaustive optimization.
    old_order = sorted(range(3), key=lambda index: (-totals[index][0], -totals[index][1], totals[index][2]))
    renumber = {old_index: new_index + 1 for new_index, old_index in enumerate(old_order)}
    return {group: renumber[fold] for group, fold in provisional.items()}


def safe_remove_generated_cv_data() -> None:
    if VARIANT_CACHE.exists():
        resolved = VARIANT_CACHE.resolve()
        if resolved.parent != SOURCE_AWARE_ROOT.resolve() or resolved.name != "cv_rgb_variant_cache":
            raise RuntimeError(f"Refusing to remove unexpected path: {resolved}")
        shutil.rmtree(resolved)
    for fold_number in FOLD_NUMBERS:
        fold_root = FOLDS_ROOT / f"fold_{fold_number}"
        if fold_root.exists():
            resolved = fold_root.resolve()
            if resolved.parent != FOLDS_ROOT.resolve():
                raise RuntimeError(f"Refusing to remove unexpected path: {resolved}")
            shutil.rmtree(resolved)
    for path in (FOLDS_ROOT / "group_assignment.csv", FOLDS_ROOT / "fold_design.json"):
        if path.exists():
            path.unlink()


def write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Gagal menulis citra: {path}")


def build_rgb_variant_cache(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    images_root = VARIANT_CACHE / "images"
    labels_root = VARIANT_CACHE / "labels"
    images_root.mkdir(parents=True, exist_ok=False)
    labels_root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    rotation_counts = {"mild_-15_to_+15": 0, "clockwise_90": 0, "counterclockwise_90": 0}

    for row in sorted(rows, key=lambda item: str(item["image_name"])):
        image_path = ALL_IMAGES / str(row["image_name"])
        label_path = ALL_LABELS / str(row["label_name"])
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Gagal membaca citra: {image_path}")
        extension = image_path.suffix
        names = {
            "original": f"{image_path.stem}__original{extension}",
            "rotation": f"{image_path.stem}__rotation{extension}",
            "blur": f"{image_path.stem}__blur{extension}",
            "brightness": f"{image_path.stem}__brightness{extension}",
        }
        shutil.copy2(image_path, images_root / names["original"])
        shutil.copy2(label_path, labels_root / f"{Path(names['original']).stem}.txt")

        rotation_kind = str(rng.choice(("mild", "cw90", "ccw90"), p=(0.60, 0.20, 0.20)))
        angle: float | None = None
        if rotation_kind == "mild":
            angle = float(rng.uniform(-15.0, 15.0))
            rotated_image, rotated_labels = comparative.rotate_mild_with_labels(image, label_path, angle)
            rotation_counts["mild_-15_to_+15"] += 1
        elif rotation_kind == "cw90":
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            rotated_labels = comparative.rotated_labels_90(label_path, clockwise=True)
            rotation_counts["clockwise_90"] += 1
        else:
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            rotated_labels = comparative.rotated_labels_90(label_path, clockwise=False)
            rotation_counts["counterclockwise_90"] += 1
        write_image(images_root / names["rotation"], rotated_image)
        (labels_root / f"{Path(names['rotation']).stem}.txt").write_text(rotated_labels, encoding="utf-8")

        blur_size = int(rng.choice((3, 5)))
        write_image(images_root / names["blur"], cv2.GaussianBlur(image, (blur_size, blur_size), 0))
        shutil.copy2(label_path, labels_root / f"{Path(names['blur']).stem}.txt")

        brightness_factor = float(rng.uniform(0.85, 1.15))
        brightness_image = np.clip(image.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
        write_image(images_root / names["brightness"], brightness_image)
        shutil.copy2(label_path, labels_root / f"{Path(names['brightness']).stem}.txt")

        records.append(
            {
                "source_image": image_path.name,
                "variants": names,
                "rotation_kind": rotation_kind,
                "rotation_angle_degrees": angle,
                "blur_kernel": [blur_size, blur_size],
                "brightness_factor": brightness_factor,
            }
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "source_images": len(rows),
        "generated_entries": len(rows) * 4,
        "augmentation_profile": "paper_mixed_rotation",
        "rotation": "60% uniform[-15,+15], 20% clockwise 90, 20% counterclockwise 90",
        "rotation_realized_counts": rotation_counts,
        "blur": "Gaussian blur kernel sampled from 3x3 or 5x5; sigma=0",
        "brightness": "multiplicative factor sampled uniformly from [0.85,1.15]",
        "records": records,
    }
    (VARIANT_CACHE / "variant_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_or_build_rgb_cache(rows: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    manifest_path = VARIANT_CACHE / "variant_manifest.json"
    if not manifest_path.is_file():
        return build_rgb_variant_cache(rows, seed)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != seed or manifest.get("source_images") != len(rows):
        raise ValueError("RGB cache tidak cocok. Jalankan dengan --rebuild-cv-data.")
    expected_images = len(rows) * 4
    images = [path for path in (VARIANT_CACHE / "images").iterdir() if path.is_file()]
    labels = list((VARIANT_CACHE / "labels").glob("*.txt"))
    if len(images) != expected_images or len(labels) != expected_images:
        raise ValueError("RGB cache tidak lengkap. Jalankan dengan --rebuild-cv-data.")
    return manifest


def write_lines(path: Path, paths: list[Path]) -> None:
    path.write_text("\n".join(str(item.resolve()) for item in paths) + "\n", encoding="utf-8")


def write_data_yaml(path: Path, train_list: Path, val_list: Path) -> None:
    data = {
        "path": str(path.parent.resolve()),
        "train": str(train_list.resolve()),
        "val": str(val_list.resolve()),
        "nc": 1,
        "names": ["pothole"],
    }
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")


def prepare_folds(args: argparse.Namespace) -> dict[tuple[str, int], Path]:
    if args.rebuild_cv_data:
        safe_remove_generated_cv_data()
    FOLDS_ROOT.mkdir(parents=True, exist_ok=True)
    rows = read_source_manifest()
    stats = group_statistics(rows)
    assignment = assign_groups(stats)
    rgb_cache = load_or_build_rgb_cache(rows, args.seed)
    rgb_records = {record["source_image"]: record for record in rgb_cache["records"]}

    assignment_rows = []
    for group in sorted(stats):
        assignment_rows.append(
            {
                "source_group": group,
                "validation_fold": assignment[group],
                "images": stats[group]["images"],
                "objects": stats[group]["objects"],
            }
        )
    with (FOLDS_ROOT / "group_assignment.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(assignment_rows[0]))
        writer.writeheader()
        writer.writerows(assignment_rows)

    output: dict[tuple[str, int], Path] = {}
    fold_payloads: list[dict[str, Any]] = []
    validation_seen: Counter[str] = Counter()
    for fold_number in FOLD_NUMBERS:
        fold_root = FOLDS_ROOT / f"fold_{fold_number}"
        baseline_root = fold_root / "baseline"
        rgb_root = fold_root / "rgb"
        baseline_root.mkdir(parents=True, exist_ok=True)
        rgb_root.mkdir(parents=True, exist_ok=True)
        validation_groups = {group for group, fold in assignment.items() if fold == fold_number}
        train_rows = [row for row in rows if row["provisional_source_group"] not in validation_groups]
        val_rows = [row for row in rows if row["provisional_source_group"] in validation_groups]
        train_groups = {str(row["provisional_source_group"]) for row in train_rows}
        val_groups = {str(row["provisional_source_group"]) for row in val_rows}
        if train_groups & val_groups:
            raise RuntimeError(f"Source-group leakage pada fold {fold_number}.")
        for row in val_rows:
            validation_seen[str(row["image_name"])] += 1

        baseline_train = [ALL_IMAGES / str(row["image_name"]) for row in train_rows]
        validation_images = [ALL_IMAGES / str(row["image_name"]) for row in val_rows]
        rgb_train: list[Path] = []
        for row in train_rows:
            record = rgb_records[str(row["image_name"])]
            for variant in ("original", "rotation", "blur", "brightness"):
                rgb_train.append(VARIANT_CACHE / "images" / record["variants"][variant])

        baseline_train_list = baseline_root / "train.txt"
        baseline_val_list = baseline_root / "val.txt"
        rgb_train_list = rgb_root / "train.txt"
        rgb_val_list = rgb_root / "val.txt"
        write_lines(baseline_train_list, baseline_train)
        write_lines(baseline_val_list, validation_images)
        write_lines(rgb_train_list, rgb_train)
        write_lines(rgb_val_list, validation_images)
        write_data_yaml(baseline_root / "data.yaml", baseline_train_list, baseline_val_list)
        write_data_yaml(rgb_root / "data.yaml", rgb_train_list, rgb_val_list)
        output[("baseline", fold_number)] = baseline_root / "data.yaml"
        output[("rgb", fold_number)] = rgb_root / "data.yaml"

        fold_payload = {
            "fold": fold_number,
            "validation_groups": sorted(val_groups),
            "training_groups": sorted(train_groups),
            "group_overlap": sorted(train_groups & val_groups),
            "baseline_training_images": len(baseline_train),
            "rgb_training_entries": len(rgb_train),
            "validation_images": len(validation_images),
            "training_objects": sum(int(row["object_count"]) for row in train_rows),
            "validation_objects": sum(int(row["object_count"]) for row in val_rows),
        }
        fold_payloads.append(fold_payload)
        (fold_root / "fold_manifest.json").write_text(
            json.dumps(fold_payload, indent=2) + "\n", encoding="utf-8"
        )

    if len(validation_seen) != len(rows) or any(count != 1 for count in validation_seen.values()):
        raise RuntimeError("Setiap gambar harus muncul tepat sekali sebagai validation out-of-fold.")
    design = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "design_version": DESIGN_VERSION,
        "method": "conservative grouped 3-fold cross-validation",
        "status": "leakage-reduced, not proven leakage-free because original capture provenance is unavailable",
        "grouping": (
            "video prefixes kept intact; all frame_* kept together; "
            "all WhatsApp images from 2026-10-18 kept together"
        ),
        "assignment_objective": "minimize normalized image-count and object-count imbalance",
        "source_images": len(rows),
        "source_objects": sum(int(row["object_count"]) for row in rows),
        "folds": fold_payloads,
    }
    (FOLDS_ROOT / "fold_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    (FOLDS_ROOT / "README.md").write_text(
        """# Conservative grouped 3-fold design

Fold ini menggunakan kelompok sumber sementara karena provenance rekaman asli
tidak tersedia. Tidak ada kelompok sementara yang terpecah antara training dan
validation dalam fold yang sama. Ukuran fold tidak sama karena `video_vid8`
sendiri memuat 65 gambar dan tidak dipecah untuk mengurangi risiko leakage.

Lihat `fold_design.json`, `group_assignment.csv`, dan `fold_N/fold_manifest.json`.
""",
        encoding="utf-8",
    )
    return output


def validation_images_for_fold(fold_number: int) -> list[Path]:
    path = FOLDS_ROOT / f"fold_{fold_number}" / "baseline" / "val.txt"
    return [Path(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def mean_matched_iou_on_paths(model: YOLO, image_paths: list[Path], args: argparse.Namespace) -> float | None:
    matched_ious: list[float] = []
    predictions = model.predict(
        source=[str(path) for path in image_paths],
        conf=args.confidence,
        iou=0.7,
        stream=True,
        verbose=False,
        device=args.device,
        imgsz=args.imgsz,
    )
    for prediction in predictions:
        image_path = Path(prediction.path)
        label_path = image_path.parent.parent / "labels" / f"{image_path.stem}.txt"
        height, width = prediction.orig_shape
        ground_truth_boxes, ground_truth_classes = comparative.yolo_to_xyxy(label_path, height, width)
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
            ious = comparative.box_iou(prediction_boxes[index], ground_truth_boxes[eligible])
            best_position = int(np.argmax(ious))
            best_iou = float(ious[best_position])
            if best_iou >= args.iou_threshold:
                unmatched[eligible[best_position]] = False
                matched_ious.append(best_iou)
    return float(np.mean(matched_ious)) if matched_ious else None


def run_fold(method: str, fold_number: int, data_yaml: Path, args: argparse.Namespace) -> dict[str, Any]:
    name = f"{method}_fold{fold_number}"
    print(f"\n{'=' * 72}\nMemulai {name}\n{'=' * 72}")
    model = YOLO(args.model)
    model.add_callback("on_model_save", comparative.save_best_f1_checkpoint)
    model.train(**comparative.training_kwargs(args, data_yaml, name))
    best_model = (model.trainer.wdir / "best_f1.pt").resolve()
    selection_path = model.trainer.save_dir / "best_f1_validation.json"
    if not best_model.is_file() or not selection_path.is_file():
        raise FileNotFoundError(f"Checkpoint F1 tidak terbentuk untuk {name}.")
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    evaluator = YOLO(str(best_model))
    metrics = evaluator.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=True,
        project=str(args.project / "fold_evaluations"),
        name=name,
    )
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fold_manifest = json.loads(
        (FOLDS_ROOT / f"fold_{fold_number}" / "fold_manifest.json").read_text(encoding="utf-8")
    )
    val_images = validation_images_for_fold(fold_number)
    return {
        "method": method,
        "fold": fold_number,
        "selected_model": str(best_model),
        "train_run_dir": str(model.trainer.save_dir.resolve()),
        "selection_metric": selection["selection_metric"],
        "selected_epoch": selection["epoch"],
        "selected_validation_precision": selection["precision"],
        "selected_validation_recall": selection["recall"],
        "selected_validation_f1": selection["f1"],
        "validation_precision": precision,
        "validation_recall": recall,
        "validation_f1": f1,
        "mean_matched_iou": mean_matched_iou_on_paths(evaluator, val_images, args),
        "validation_images": fold_manifest["validation_images"],
        "validation_objects": fold_manifest["validation_objects"],
        "training_images_or_entries": (
            fold_manifest["baseline_training_images"]
            if method == "baseline"
            else fold_manifest["rgb_training_entries"]
        ),
    }


def protocol(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "model": args.model,
        "epochs": args.epochs,
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "optimizer": "auto",
        "patience": 0,
        "seed": args.seed,
        "deterministic": True,
        "training_strategy": comparative.training_strategy(args),
        "frozen_model_layers": args.freeze,
        "checkpoint_selection": "maximum F1 on each fold's original validation images",
        "online_augmentations": "disabled",
        "cv_design": "conservative grouped 3-fold",
        "rgb_offline_augmentations": [
            comparative.rotation_description("paper_mixed_rotation"),
            "Gaussian blur kernel sampled from 3x3 or 5x5; sigma=0",
            comparative.brightness_description("paper_mixed_rotation"),
        ],
        "independent_test_set": "none; all 141 originals are evaluated once out-of-fold",
        "provenance_limitation": "capture-event identity unavailable; grouping is conservative and filename-derived",
        "mean_matched_iou_threshold": args.iou_threshold,
        "mean_matched_iou_confidence": args.confidence,
    }


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    aggregates: dict[str, Any] = {}
    metric_names = ("validation_precision", "validation_recall", "validation_f1", "mean_matched_iou")
    for method in METHODS:
        rows = sorted((row for row in results if row["method"] == method), key=lambda row: row["fold"])
        if not rows:
            continue
        aggregate: dict[str, Any] = {"completed_folds": [row["fold"] for row in rows]}
        for metric in metric_names:
            pairs = [(float(row[metric]), int(row["validation_images"])) for row in rows if row[metric] is not None]
            values = [value for value, _ in pairs]
            weights = [weight for _, weight in pairs]
            if values:
                aggregate[metric] = {
                    "macro_mean": statistics.mean(values),
                    "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
                    "image_weighted_mean": sum(value * weight for value, weight in pairs) / sum(weights),
                }
            else:
                aggregate[metric] = {
                    "macro_mean": None,
                    "sample_standard_deviation": None,
                    "image_weighted_mean": None,
                }
        aggregates[method] = aggregate

    baseline = {row["fold"]: row for row in results if row["method"] == "baseline"}
    rgb = {row["fold"]: row for row in results if row["method"] == "rgb"}
    common = sorted(set(baseline) & set(rgb))
    if common:
        differences = [rgb[fold]["validation_f1"] - baseline[fold]["validation_f1"] for fold in common]
        aggregates["paired_rgb_minus_baseline_f1"] = {
            "folds": common,
            "differences": differences,
            "mean_difference": statistics.mean(differences),
            "rgb_wins": sum(difference > 0 for difference in differences),
        }
    return aggregates


def load_progress(args: argparse.Namespace) -> list[dict[str, Any]]:
    summary_path = args.project / "grouped_cv_summary.json"
    if not summary_path.is_file():
        return []
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if payload.get("protocol") != protocol(args):
        raise ValueError(f"{summary_path} memakai protokol berbeda. Gunakan --project baru.")
    return payload.get("results", [])


def write_summary(results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    args.project.mkdir(parents=True, exist_ok=True)
    results = sorted(results, key=lambda row: (METHODS.index(row["method"]), row["fold"]))
    payload = {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": protocol(args),
        "fold_design": str((FOLDS_ROOT / "fold_design.json").resolve()),
        "results": results,
        "aggregates": aggregate_results(results),
    }
    json_path = args.project / "grouped_cv_summary.json"
    csv_path = args.project / "grouped_cv_summary.csv"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
    print(f"Ringkasan progres: {json_path}")


def main() -> None:
    args = parse_args()
    args.project = args.project.expanduser().resolve()
    args.augmentation_profile = "paper_mixed_rotation"
    if args.device.lower() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Aktifkan environment GPU atau gunakan --device cpu untuk uji.")

    data_yamls = prepare_folds(args)
    design = json.loads((FOLDS_ROOT / "fold_design.json").read_text(encoding="utf-8"))
    for fold in design["folds"]:
        print(
            f"Fold {fold['fold']}: train={fold['baseline_training_images']} originals "
            f"({fold['rgb_training_entries']} RGB entries), val={fold['validation_images']}; "
            f"val groups={fold['validation_groups']}"
        )
    if args.prepare_only:
        print("Grouped folds dan RGB cache siap; training belum dijalankan (--prepare-only).")
        return

    results = load_progress(args)
    completed = {(row["method"], int(row["fold"])) for row in results}
    for method in args.methods:
        for fold_number in args.folds:
            key = (method, fold_number)
            if key in completed and not args.rerun_completed:
                print(f"Melewati {method} fold {fold_number}: sudah tercatat di ringkasan.")
                continue
            result = run_fold(method, fold_number, data_yamls[key], args)
            results = [row for row in results if (row["method"], int(row["fold"])) != key]
            results.append(result)
            write_summary(results, args)
    write_summary(results, args)
    print("Seluruh method/fold yang diminta selesai.")


if __name__ == "__main__":
    main()
