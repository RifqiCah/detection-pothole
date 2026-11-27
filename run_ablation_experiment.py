#!/usr/bin/env python3
"""Run the controlled R/G/B augmentation ablation study.

The seven generated training sets all contain four entries per source image:

    C0:  original + original + original + original
    R:   original + rotation + original + original
    G:   original + original + blur + original
    B:   original + original + original + brightness
    RG:  original + rotation + blur + original
    RB:  original + rotation + original + brightness
    GB:  original + original + blur + brightness

Disabled transformation slots are byte-identical copies of the original image.
Validation and test always use the original, unmodified splits.  The existing
RGB mixed-rotation run is reused as a reference and is not trained again.
"""

from __future__ import annotations

import argparse
import csv
import filecmp
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import yaml

import run_comparative_experiment as comparative


PROJECT_ROOT = Path(__file__).resolve().parent
ABLATION_DATA_ROOT = PROJECT_ROOT / "datasets_ablation"
DEFAULT_PROJECT = PROJECT_ROOT / "runs" / "ablation_study"
EXISTING_RGB_SUMMARY = (
    PROJECT_ROOT / "runs" / "comparative_mixed_rotation" / "augmented_job" / "comparison_summary.json"
)
EXISTING_RGB_DATASET = PROJECT_ROOT / "dataset_augmented_mixed_rotation"

CONFIGURATIONS: dict[str, frozenset[str]] = {
    "c0": frozenset(),
    "r": frozenset({"rotation"}),
    "g": frozenset({"blur"}),
    "b": frozenset({"brightness"}),
    "rg": frozenset({"rotation", "blur"}),
    "rb": frozenset({"rotation", "brightness"}),
    "gb": frozenset({"blur", "brightness"}),
}
CONFIGURATION_ORDER = tuple(CONFIGURATIONS)
SLOTS = ("rotation", "blur", "brightness")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configs",
        nargs="+",
        choices=CONFIGURATION_ORDER,
        default=list(CONFIGURATION_ORDER),
        help="Configurations to run sequentially (default: all seven).",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="Pretrained YOLO checkpoint.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="0", help="CUDA device, for example 0 or 1.")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--freeze",
        type=int,
        default=0,
        help="Keep 0 for the same full fine-tuning protocol as the existing RGB run.",
    )
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument(
        "--rebuild-datasets",
        action="store_true",
        help="Recreate only datasets_ablation; previous training results are not removed.",
    )
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Prepare and validate datasets without starting training.",
    )
    parser.add_argument(
        "--rerun-completed",
        action="store_true",
        help="Train requested configurations even if they already occur in the progress summary.",
    )
    return parser.parse_args()


def link_or_copy(source: Path, destination: Path) -> None:
    """Create a space-efficient immutable dataset entry, with a copy fallback."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def write_image(path: Path, image: np.ndarray) -> None:
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Gagal menulis citra: {path}")


def safe_rebuild_ablation_datasets() -> None:
    resolved = ABLATION_DATA_ROOT.resolve()
    if resolved.parent != PROJECT_ROOT.resolve() or resolved.name != "datasets_ablation":
        raise RuntimeError(f"Refusing to remove unexpected directory: {resolved}")
    shutil.rmtree(resolved)


def build_variant_cache(seed: int) -> dict[str, Any]:
    """Generate exactly the R/G/B variants used by the existing RGB seed."""
    source_config = comparative.load_source_config()
    source_root = Path(source_config["path"]).expanduser().resolve()
    source_images = source_root / "train" / "images"
    source_labels = source_root / "train" / "labels"
    files = comparative.image_files(source_images)
    if not files:
        raise ValueError(f"Tidak ada citra training di {source_images}")

    cache_root = ABLATION_DATA_ROOT / "_variant_cache"
    cache_images = cache_root / "images"
    cache_labels = cache_root / "labels"
    cache_images.mkdir(parents=True, exist_ok=False)
    cache_labels.mkdir(parents=True, exist_ok=False)

    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    rotation_counts = {"mild_-15_to_+15": 0, "clockwise_90": 0, "counterclockwise_90": 0}

    for image_path in files:
        label_path = source_labels / f"{image_path.stem}.txt"
        if not label_path.is_file():
            raise FileNotFoundError(f"Label tidak ditemukan: {label_path}")
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Gagal membaca citra: {image_path}")

        extension = image_path.suffix
        canonical = {
            "original": f"{image_path.stem}__original{extension}",
            "rotation": f"{image_path.stem}__rotation{extension}",
            "blur": f"{image_path.stem}__blur{extension}",
            "brightness": f"{image_path.stem}__brightness{extension}",
        }
        link_or_copy(image_path, cache_images / canonical["original"])
        link_or_copy(label_path, cache_labels / f"{Path(canonical['original']).stem}.txt")

        rotation_kind = str(rng.choice(("mild", "cw90", "ccw90"), p=(0.60, 0.20, 0.20)))
        angle: float | None = None
        if rotation_kind == "mild":
            angle = float(rng.uniform(-15.0, 15.0))
            rotated_image, rotated_labels = comparative.rotate_mild_with_labels(image, label_path, angle)
            old_rotation_suffix = "rot_mild"
            rotation_counts["mild_-15_to_+15"] += 1
        elif rotation_kind == "cw90":
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            rotated_labels = comparative.rotated_labels_90(label_path, clockwise=True)
            old_rotation_suffix = "rot_cw90"
            rotation_counts["clockwise_90"] += 1
        else:
            rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
            rotated_labels = comparative.rotated_labels_90(label_path, clockwise=False)
            old_rotation_suffix = "rot_ccw90"
            rotation_counts["counterclockwise_90"] += 1
        write_image(cache_images / canonical["rotation"], rotated_image)
        (cache_labels / f"{Path(canonical['rotation']).stem}.txt").write_text(
            rotated_labels, encoding="utf-8"
        )

        blur_size = int(rng.choice((3, 5)))
        write_image(
            cache_images / canonical["blur"],
            cv2.GaussianBlur(image, (blur_size, blur_size), 0),
        )
        link_or_copy(label_path, cache_labels / f"{Path(canonical['blur']).stem}.txt")

        brightness_factor = float(rng.uniform(0.85, 1.15))
        brightness_image = np.clip(image.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)
        write_image(cache_images / canonical["brightness"], brightness_image)
        link_or_copy(label_path, cache_labels / f"{Path(canonical['brightness']).stem}.txt")

        records.append(
            {
                "source_image": image_path.name,
                "source_label": label_path.name,
                "canonical": canonical,
                "rotation_kind": rotation_kind,
                "rotation_angle_degrees": angle,
                "old_rotation_suffix": old_rotation_suffix,
                "blur_kernel": [blur_size, blur_size],
                "brightness_factor": brightness_factor,
            }
        )

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "source_train_images": len(files),
        "transform_protocol": {
            "rotation": "60% uniform[-15,+15], 20% clockwise 90, 20% counterclockwise 90",
            "rotation_realized_counts": rotation_counts,
            "blur": "Gaussian blur; kernel sampled from 3x3 or 5x5; sigma=0",
            "brightness": "multiplicative factor sampled uniformly from [0.85,1.15]",
        },
        "records": records,
    }
    (cache_root / "variant_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def load_or_build_variant_cache(seed: int) -> dict[str, Any]:
    manifest_path = ABLATION_DATA_ROOT / "_variant_cache" / "variant_manifest.json"
    if not manifest_path.is_file():
        return build_variant_cache(seed)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("seed") != seed:
        raise ValueError(
            f"Cache menggunakan seed {manifest.get('seed')}, tetapi command meminta seed {seed}. "
            "Gunakan --rebuild-datasets untuk membuat ulang."
        )
    return manifest


def verify_cache_against_existing_rgb(manifest: dict[str, Any]) -> dict[str, Any]:
    """Prove that cached variants are byte-identical to the existing RGB dataset."""
    if not EXISTING_RGB_DATASET.is_dir():
        return {"status": "not_checked", "reason": f"not found: {EXISTING_RGB_DATASET}"}

    cache_root = ABLATION_DATA_ROOT / "_variant_cache"
    comparisons = 0
    for record in manifest["records"]:
        source = Path(record["source_image"])
        stem, extension = source.stem, source.suffix
        old_names = {
            "original": source.name,
            "rotation": f"{stem}__{record['old_rotation_suffix']}{extension}",
            "blur": f"{stem}__blur{extension}",
            "brightness": f"{stem}__brightness{extension}",
        }
        for variant in ("original", "rotation", "blur", "brightness"):
            cached_image = cache_root / "images" / record["canonical"][variant]
            old_image = EXISTING_RGB_DATASET / "train" / "images" / old_names[variant]
            cached_label = cache_root / "labels" / f"{Path(record['canonical'][variant]).stem}.txt"
            old_label = EXISTING_RGB_DATASET / "train" / "labels" / f"{Path(old_names[variant]).stem}.txt"
            if not old_image.is_file() or not old_label.is_file():
                raise FileNotFoundError(f"Varian RGB lama tidak lengkap untuk {source.name}: {variant}")
            if not filecmp.cmp(cached_image, old_image, shallow=False):
                raise ValueError(f"Citra cache tidak identik dengan RGB lama: {cached_image}")
            if not filecmp.cmp(cached_label, old_label, shallow=False):
                raise ValueError(f"Label cache tidak identik dengan RGB lama: {cached_label}")
            comparisons += 2
    return {"status": "passed", "byte_identical_file_comparisons": comparisons}


def count_objects(label_directory: Path) -> int:
    return sum(
        1
        for label_path in label_directory.glob("*.txt")
        for line in label_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    )


def validate_dataset(configuration: str, expected_images: int, expected_objects: int) -> Path:
    config_root = ABLATION_DATA_ROOT / configuration
    images = comparative.image_files(config_root / "train" / "images")
    labels = sorted((config_root / "train" / "labels").glob("*.txt"))
    image_stems = {path.stem for path in images}
    label_stems = {path.stem for path in labels}
    if len(images) != expected_images or len(labels) != expected_images:
        raise ValueError(
            f"Dataset {configuration} tidak lengkap: {len(images)} images, {len(labels)} labels; "
            f"expected {expected_images}."
        )
    if image_stems != label_stems:
        raise ValueError(f"Nama image/label tidak berpasangan pada konfigurasi {configuration}.")
    objects = count_objects(config_root / "train" / "labels")
    if objects != expected_objects:
        raise ValueError(
            f"Jumlah objek {configuration}={objects}, sedangkan kontrol mengharapkan {expected_objects}."
        )
    data_yaml = config_root / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(data_yaml)
    return data_yaml


def build_configuration_dataset(
    configuration: str,
    manifest: dict[str, Any],
    source_config: dict[str, Any],
) -> Path:
    enabled = CONFIGURATIONS[configuration]
    config_root = ABLATION_DATA_ROOT / configuration
    if config_root.exists():
        raise FileExistsError(
            f"{config_root} sudah ada tetapi belum tervalidasi. Periksa atau gunakan --rebuild-datasets."
        )
    destination_images = config_root / "train" / "images"
    destination_labels = config_root / "train" / "labels"
    destination_images.mkdir(parents=True)
    destination_labels.mkdir(parents=True)
    cache_root = ABLATION_DATA_ROOT / "_variant_cache"

    for record in manifest["records"]:
        source = Path(record["source_image"])
        extension = source.suffix
        entries = [("original", "original")]
        entries.extend((f"slot_{slot}", slot if slot in enabled else "original") for slot in SLOTS)
        for destination_suffix, source_variant in entries:
            destination_name = f"{source.stem}__{destination_suffix}{extension}"
            cached_name = record["canonical"][source_variant]
            link_or_copy(cache_root / "images" / cached_name, destination_images / destination_name)
            link_or_copy(
                cache_root / "labels" / f"{Path(cached_name).stem}.txt",
                destination_labels / f"{Path(destination_name).stem}.txt",
            )

    source_root = Path(source_config["path"]).expanduser().resolve()
    data = {
        "path": str(config_root.resolve()),
        "train": "train/images",
        "val": str((source_root / "valid" / "images").resolve()),
        "test": str((source_root / "test" / "images").resolve()),
        "nc": source_config.get("nc", len(source_config["names"])),
        "names": source_config["names"],
    }
    data_yaml = config_root / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    dataset_manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": configuration.upper(),
        "enabled_transformations": sorted(enabled),
        "entries_per_source": {
            "original": "original",
            "rotation_slot": "rotation" if "rotation" in enabled else "original control copy",
            "blur_slot": "blur" if "blur" in enabled else "original control copy",
            "brightness_slot": "brightness" if "brightness" in enabled else "original control copy",
        },
        "source_train_images": len(manifest["records"]),
        "training_entries": len(manifest["records"]) * 4,
        "augmentation_seed": manifest["seed"],
        "validation_and_test": "original, unmodified",
    }
    (config_root / "ablation_manifest.json").write_text(
        json.dumps(dataset_manifest, indent=2) + "\n", encoding="utf-8"
    )
    return data_yaml


def prepare_datasets(args: argparse.Namespace) -> dict[str, Path]:
    if args.rebuild_datasets and ABLATION_DATA_ROOT.exists():
        print(f"Menghapus dataset ablasi lama: {ABLATION_DATA_ROOT}")
        safe_rebuild_ablation_datasets()
    ABLATION_DATA_ROOT.mkdir(parents=True, exist_ok=True)

    source_config = comparative.load_source_config()
    source_root = Path(source_config["path"]).expanduser().resolve()
    source_labels = source_root / "train" / "labels"
    source_images = comparative.image_files(source_root / "train" / "images")
    source_objects = count_objects(source_labels)
    expected_images = len(source_images) * 4
    expected_objects = source_objects * 4

    manifest = load_or_build_variant_cache(args.seed)
    verification = verify_cache_against_existing_rgb(manifest)
    print(f"Verifikasi terhadap RGB lama: {verification}")

    data_yamls: dict[str, Path] = {}
    for configuration in args.configs:
        config_root = ABLATION_DATA_ROOT / configuration
        if not config_root.exists():
            print(f"Membuat dataset {configuration.upper()} ...")
            build_configuration_dataset(configuration, manifest, source_config)
        data_yamls[configuration] = validate_dataset(configuration, expected_images, expected_objects)
        print(
            f"Dataset {configuration.upper()} valid: {expected_images} images, "
            f"{expected_objects} objects; val/test original."
        )

    verification_path = ABLATION_DATA_ROOT / "verification.json"
    verification_path.write_text(
        json.dumps(
            {
                "checked_at_utc": datetime.now(timezone.utc).isoformat(),
                "existing_rgb_equivalence": verification,
                "training_images_per_configuration": expected_images,
                "training_objects_per_configuration": expected_objects,
                "validation_and_test": "original, unmodified",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return data_yamls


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
        "checkpoint_selection": "maximum F1 on the original validation split",
        "online_augmentations": "disabled",
        "rotation": comparative.rotation_description("paper_mixed_rotation"),
        "blur": "Gaussian blur kernel sampled from 3x3 or 5x5; sigma=0",
        "brightness": comparative.brightness_description("paper_mixed_rotation"),
        "training_entries_per_configuration": 396,
        "validation_and_test": "original, unmodified",
        "mean_matched_iou_threshold": args.iou_threshold,
        "mean_matched_iou_confidence": args.confidence,
    }


def load_existing_results(args: argparse.Namespace) -> list[dict[str, Any]]:
    summary_path = args.project / "ablation_summary.json"
    if not summary_path.is_file():
        return []
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    existing_protocol = payload.get("protocol")
    if existing_protocol != protocol(args):
        raise ValueError(
            f"{summary_path} memakai protokol berbeda. Gunakan --project baru agar hasil tidak tercampur."
        )
    return [result for result in payload.get("results", []) if result.get("configuration") != "RGB"]


def existing_rgb_reference(args: argparse.Namespace) -> dict[str, Any] | None:
    if not EXISTING_RGB_SUMMARY.is_file():
        return None
    payload = json.loads(EXISTING_RGB_SUMMARY.read_text(encoding="utf-8"))
    rgb_protocol = payload.get("protocol", {})
    compatible = all(
        (
            rgb_protocol.get("model") == args.model,
            rgb_protocol.get("epochs") == args.epochs,
            rgb_protocol.get("image_size") == args.imgsz,
            rgb_protocol.get("batch_size") == args.batch,
            rgb_protocol.get("seed") == args.seed,
            rgb_protocol.get("frozen_model_layers") == args.freeze,
        )
    )
    if not compatible or not payload.get("results"):
        print("RGB lama tidak dimasukkan ke ringkasan karena protokol command berbeda.")
        return None
    return {
        "configuration": "RGB",
        "enabled_transformations": "rotation,blur,brightness",
        "result_origin": "existing_mixed_rotation_reference",
        **payload["results"][0],
    }


def write_summary(results: list[dict[str, Any]], args: argparse.Namespace) -> None:
    args.project.mkdir(parents=True, exist_ok=True)
    ordered: list[dict[str, Any]] = []
    by_configuration = {result["configuration"].lower(): result for result in results}
    for configuration in CONFIGURATION_ORDER:
        if configuration in by_configuration:
            ordered.append(by_configuration[configuration])
    rgb = existing_rgb_reference(args)
    if rgb is not None:
        ordered.append(rgb)

    json_path = args.project / "ablation_summary.json"
    csv_path = args.project / "ablation_summary.csv"
    json_path.write_text(
        json.dumps(
            {
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                "protocol": protocol(args),
                "design": {
                    code.upper(): sorted(transformations)
                    for code, transformations in CONFIGURATIONS.items()
                },
                "results": ordered,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if ordered:
        fieldnames: list[str] = []
        for result in ordered:
            for key in result:
                if key not in fieldnames:
                    fieldnames.append(key)
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(ordered)
    print(f"Ringkasan sementara: {json_path}")


def main() -> None:
    args = parse_args()
    args.project = args.project.expanduser().resolve()
    # The shared comparative runner expects this field when writing metadata.
    args.augmentation_profile = "paper_mixed_rotation"
    if args.device.lower() != "cpu" and not torch.cuda.is_available():
        raise RuntimeError("CUDA tidak tersedia. Gunakan environment GPU atau --device cpu untuk uji singkat.")

    data_yamls = prepare_datasets(args)
    if args.prepare_only:
        print("Semua dataset ablasi siap. Training belum dijalankan (--prepare-only).")
        return

    results = load_existing_results(args)
    completed = {result["configuration"].lower() for result in results}
    for configuration in args.configs:
        if configuration in completed and not args.rerun_completed:
            print(f"Melewati {configuration.upper()}: sudah tercatat di ringkasan.")
            continue
        result = comparative.run_experiment(
            f"ablation_{configuration}",
            data_yamls[configuration],
            args,
        )
        record = {
            "configuration": configuration.upper(),
            "enabled_transformations": ",".join(sorted(CONFIGURATIONS[configuration])) or "none",
            "result_origin": "new_ablation_run",
            **result,
        }
        results = [item for item in results if item["configuration"].lower() != configuration]
        results.append(record)
        write_summary(results, args)

    write_summary(results, args)
    print("Seluruh konfigurasi yang diminta selesai.")


if __name__ == "__main__":
    main()
