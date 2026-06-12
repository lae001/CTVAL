"""
Сравнение старой и улучшенной валидации DICOM-исследований.

Пример:
    python scripts/compare_validation.py --test-dir test/test_dataset_external --output validation_comparison.json
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

# Добавляем корень проекта в PYTHONPATH
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from lungscan_tester import dataset_builder
from lungscan_tester.validation import validate_chest_ct_study


def compare_on_zip(zip_path: str, require_body_part_chest: bool = False, bpreg_enabled: bool = False) -> dict:
    """Сравнивает старую и новую валидацию для одного ZIP-архива."""
    with tempfile.TemporaryDirectory(prefix="val_cmp_") as tmpdir:
        # Распаковываем ZIP для старой валидации
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmpdir)
        except Exception as e:
            return {
                "zip": os.path.basename(zip_path),
                "error": f"extract_failed:{e}",
            }

        old_info = dataset_builder.classify_study_orientation(tmpdir, max_samples=3)
        new_info = validate_chest_ct_study(
            zip_path,
            min_slices=10,
            require_body_part_chest=require_body_part_chest,
            bpreg_enabled=bpreg_enabled,
        )

        return {
            "zip": os.path.basename(zip_path),
            "old_orientation": old_info.get("orientation"),
            "old_confidence": old_info.get("confidence"),
            "old_modality": old_info.get("modality"),
            "old_slices_count": old_info.get("slices_count"),
            "new_orientation": new_info.get("orientation"),
            "new_valid": new_info.get("valid"),
            "new_reason": new_info.get("reason"),
            "new_is_chest": new_info.get("is_chest"),
            "new_body_part": new_info.get("body_part"),
            "new_modality": new_info.get("modality"),
            "new_slices_count": new_info.get("slices_count"),
            "new_details": new_info.get("details"),
        }


def main():
    parser = argparse.ArgumentParser(description="Сравнение валидации DICOM")
    parser.add_argument(
        "--test-dir",
        default="test/test_dataset_external",
        help="Директория с ZIP-архивами DICOM",
    )
    parser.add_argument(
        "--require-body-part-chest",
        action="store_true",
        help="Требовать BodyPartExamined == chest",
    )
    parser.add_argument(
        "--bpreg",
        action="store_true",
        help="Дополнительно проверять через BodyPartRegression (bpreg)",
    )
    parser.add_argument(
        "--output",
        default="validation_comparison.json",
        help="Путь к JSON-файлу с результатами",
    )
    args = parser.parse_args()

    test_dir = Path(args.test_dir)
    if not test_dir.is_dir():
        print(f"[ERROR] Директория не найдена: {test_dir}")
        sys.exit(1)

    zip_files = sorted([f for f in test_dir.iterdir() if f.suffix.lower() == ".zip"])
    print(f"[INFO] Найдено ZIP-архивов: {len(zip_files)} в {test_dir}")

    results = []
    for i, zp in enumerate(zip_files, 1):
        print(f"[{i}/{len(zip_files)}] {zp.name} ...", flush=True)
        row = compare_on_zip(
            str(zp),
            require_body_part_chest=args.require_body_part_chest,
            bpreg_enabled=args.bpreg,
        )
        results.append(row)

    # Сводка
    total = len(results)
    errors = sum(1 for r in results if "error" in r)
    old_axial = sum(
        1 for r in results if r.get("old_orientation") == "axial" and "error" not in r
    )
    new_valid = sum(1 for r in results if r.get("new_valid") is True and "error" not in r)
    new_rejected = total - new_valid - errors

    summary = {
        "test_dir": str(test_dir),
        "total": total,
        "errors": errors,
        "old_axial_count": old_axial,
        "new_valid_count": new_valid,
        "new_rejected_count": new_rejected,
    }

    output_path = Path(args.output)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)
    print(f"[SAVE] Результаты сохранены: {output_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
