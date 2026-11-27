#!/usr/bin/env python3
"""Consolidate the original dataset and audit capture-source leakage.

This script does not create train/validation/test folds.  It first builds a
lossless, source-aware inventory so ambiguous source groups can be reviewed
before any leakage-free split is generated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_ROOT = PROJECT_ROOT / "dataset_source_aware"
SPLITS = ("train", "valid", "test")
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recreate only dataset_source_aware; the original dataset and training runs are untouched.",
    )
    return parser.parse_args()


def safe_remove_output() -> None:
    resolved = OUTPUT_ROOT.resolve()
    if resolved.parent != PROJECT_ROOT.resolve() or resolved.name != "dataset_source_aware":
        raise RuntimeError(f"Refusing to remove unexpected directory: {resolved}")
    shutil.rmtree(resolved)


def copy_file(source: Path, destination: Path) -> None:
    """Keep the source-aware workspace physically independent of dataset/."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def object_count(label_path: Path) -> int:
    return sum(bool(line.strip()) for line in label_path.read_text(encoding="utf-8").splitlines())


def infer_source(filename: str) -> dict[str, Any]:
    video = re.match(r"(?P<video>vid\d+)_(?P<frame>\d+)_", filename, flags=re.IGNORECASE)
    if video:
        video_id = video.group("video").lower()
        return {
            "provenance_type": "video_frame",
            "provisional_source_group": f"video_{video_id}",
            "frame_number": int(video.group("frame")),
            "group_status": "inferred_from_filename_review_recommended",
            "review_note": "Confirm that this prefix denotes one original recording.",
        }

    frame = re.match(r"frame_(?P<frame>\d+)_", filename, flags=re.IGNORECASE)
    if frame:
        return {
            "provenance_type": "frame_unknown_origin",
            "provisional_source_group": "UNRESOLVED_FRAME_SOURCE",
            "frame_number": int(frame.group("frame")),
            "group_status": "manual_review_required",
            "review_note": "Map this image to its original video/session before splitting.",
        }

    whatsapp = re.match(r"WhatsApp-Image-(?P<date>\d{4}-\d{2}-\d{2})-", filename)
    if whatsapp:
        capture_date = whatsapp.group("date")
        return {
            "provenance_type": "phone_photo",
            "provisional_source_group": f"whatsapp_session_{capture_date}",
            "frame_number": "",
            "group_status": "conservative_date_group_manual_review_required",
            "review_note": "Split into independent sessions only when location/time provenance is known.",
        }

    return {
        "provenance_type": "unknown",
        "provisional_source_group": "UNRESOLVED_OTHER_SOURCE",
        "frame_number": "",
        "group_status": "manual_review_required",
        "review_note": "Identify capture source before splitting.",
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if OUTPUT_ROOT.exists():
        if not args.rebuild:
            raise FileExistsError(f"{OUTPUT_ROOT} already exists. Use --rebuild to recreate it safely.")
        safe_remove_output()

    all_images = OUTPUT_ROOT / "all" / "images"
    all_labels = OUTPUT_ROOT / "all" / "labels"
    audit_root = OUTPUT_ROOT / "audit"
    folds_root = OUTPUT_ROOT / "folds"
    all_images.mkdir(parents=True)
    all_labels.mkdir(parents=True)
    audit_root.mkdir(parents=True)
    folds_root.mkdir(parents=True)

    manifest: list[dict[str, Any]] = []
    hashes: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    source_names: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)

    for split in SPLITS:
        image_directory = SOURCE_ROOT / split / "images"
        label_directory = SOURCE_ROOT / split / "labels"
        for image_path in sorted(
            path
            for path in image_directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            label_path = label_directory / f"{image_path.stem}.txt"
            if not label_path.is_file():
                raise FileNotFoundError(f"Missing label: {label_path}")
            if (all_images / image_path.name).exists() or (all_labels / label_path.name).exists():
                raise ValueError(f"Filename collision after consolidation: {image_path.name}")

            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Cannot read image: {image_path}")
            height, width = image.shape[:2]
            digest = sha256(image_path)
            source_info = infer_source(image_path.name)
            raw_source_name = image_path.name.split(".rf.", maxsplit=1)[0]
            row = {
                "image_name": image_path.name,
                "label_name": label_path.name,
                "current_split": split,
                "raw_source_name": raw_source_name,
                **source_info,
                "object_count": object_count(label_path),
                "width": width,
                "height": height,
                "sha256": digest,
                "original_image_path": str(image_path.resolve()),
                "original_label_path": str(label_path.resolve()),
            }
            manifest.append(row)
            hashes[digest].append(row)
            source_names[raw_source_name].append(row)
            copy_file(image_path, all_images / image_path.name)
            copy_file(label_path, all_labels / label_path.name)

    manifest_fields = [
        "image_name",
        "label_name",
        "current_split",
        "raw_source_name",
        "provenance_type",
        "provisional_source_group",
        "frame_number",
        "group_status",
        "review_note",
        "object_count",
        "width",
        "height",
        "sha256",
        "original_image_path",
        "original_label_path",
    ]
    write_csv(audit_root / "source_manifest.csv", manifest, manifest_fields)

    unresolved = [row for row in manifest if "review_required" in str(row["group_status"])]
    write_csv(audit_root / "manual_review_required.csv", unresolved, manifest_fields)

    group_splits: defaultdict[str, Counter[str]] = defaultdict(Counter)
    group_objects: defaultdict[str, int] = defaultdict(int)
    for row in manifest:
        group = str(row["provisional_source_group"])
        group_splits[group][str(row["current_split"])] += 1
        group_objects[group] += int(row["object_count"])
    overlap_rows: list[dict[str, Any]] = []
    for group in sorted(group_splits):
        counts = group_splits[group]
        occupied = [split for split in SPLITS if counts[split]]
        overlap_rows.append(
            {
                "provisional_source_group": group,
                "train_images": counts["train"],
                "valid_images": counts["valid"],
                "test_images": counts["test"],
                "total_images": sum(counts.values()),
                "total_objects": group_objects[group],
                "occupied_current_splits": ",".join(occupied),
                "cross_split_overlap": "yes" if len(occupied) > 1 else "no",
            }
        )
    write_csv(
        audit_root / "current_source_overlap.csv",
        overlap_rows,
        [
            "provisional_source_group",
            "train_images",
            "valid_images",
            "test_images",
            "total_images",
            "total_objects",
            "occupied_current_splits",
            "cross_split_overlap",
        ],
    )

    exact_duplicates = [rows for rows in hashes.values() if len(rows) > 1]
    duplicate_payload = {
        "duplicate_sha256_groups": len(exact_duplicates),
        "groups": [
            [
                {"image_name": row["image_name"], "current_split": row["current_split"]}
                for row in rows
            ]
            for rows in exact_duplicates
        ],
    }
    (audit_root / "exact_duplicate_report.json").write_text(
        json.dumps(duplicate_payload, indent=2) + "\n", encoding="utf-8"
    )

    collision_rows: list[dict[str, Any]] = []
    for raw_name, rows in sorted(source_names.items()):
        if len(rows) > 1:
            collision_rows.append(
                {
                    "raw_source_name": raw_name,
                    "occurrences": len(rows),
                    "image_names": " | ".join(str(row["image_name"]) for row in rows),
                    "current_splits": " | ".join(str(row["current_split"]) for row in rows),
                    "note": "Same pre-Roboflow name; verify whether files came from different sources.",
                }
            )
    write_csv(
        audit_root / "raw_name_collisions.csv",
        collision_rows,
        ["raw_source_name", "occurrences", "image_names", "current_splits", "note"],
    )

    split_counts = Counter(str(row["current_split"]) for row in manifest)
    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "original_dataset_unchanged": True,
        "total_images": len(manifest),
        "total_labels": len(manifest),
        "total_objects": sum(int(row["object_count"]) for row in manifest),
        "current_split_images": dict(split_counts),
        "exact_duplicate_groups": len(exact_duplicates),
        "provisional_source_groups": len(group_splits),
        "groups_overlapping_current_splits": sum(
            row["cross_split_overlap"] == "yes" for row in overlap_rows
        ),
        "manual_review_rows": len(unresolved),
        "ready_for_grouped_split": False,
        "blocking_reason": (
            "Resolve frame_* origins and confirm video/WhatsApp capture groups in source_manifest.csv."
        ),
    }
    (audit_root / "audit_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    (OUTPUT_ROOT / "README.md").write_text(
        """# Source-aware pothole dataset

Folder ini disiapkan untuk membangun pembagian data yang mencegah frame dari
sumber pengambilan yang sama tersebar pada training, validation, dan test.
Dataset asli di `dataset/` dan seluruh hasil eksperimen lama tidak diubah.

## Status

Folder ini masih berada pada tahap audit sumber, belum boleh digunakan untuk
training. Periksa `audit/source_manifest.csv`,
`audit/manual_review_required.csv`, `audit/current_source_overlap.csv`,
`audit/raw_name_collisions.csv`, dan `audit/audit_summary.json`.

## Aturan split berikutnya

1. Konfirmasi kelompok `video_vid7`, `video_vid8`, `video_vid10`, dan
   `video_vid11` dari sumber rekaman asli.
2. Petakan semua `frame_*` ke video atau sesi pengambilannya.
3. Kelompokkan WhatsApp berdasarkan sesi/lokasi pengambilan yang sebenarnya.
4. Buat grouped split atau grouped cross-validation dari gambar asli.
5. Lakukan augmentasi hanya setelah training images suatu fold ditetapkan.
6. Pastikan irisan source group antara train, validation, dan test kosong.

Folder `all/` merupakan salinan penuh sehingga independen dari `dataset/`.
Folder `folds/` awalnya kosong dan dapat diisi oleh
`run_grouped_cv_experiment.py` menggunakan pengelompokan konservatif.
""",
        encoding="utf-8",
    )
    (folds_root / "README.md").write_text(
        """# Fold output

Folder ini sengaja belum berisi split. Fold baru dibuat setelah semua sumber
yang ditandai pada `../audit/manual_review_required.csv` selesai dikonfirmasi.
""",
        encoding="utf-8",
    )

    print(
        f"Source-aware audit ready: {OUTPUT_ROOT}\n"
        f"Images={summary['total_images']}, objects={summary['total_objects']}, "
        f"overlapping provisional groups={summary['groups_overlapping_current_splits']}, "
        f"manual-review rows={summary['manual_review_rows']}."
    )


if __name__ == "__main__":
    main()
