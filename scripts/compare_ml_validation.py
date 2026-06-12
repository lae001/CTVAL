"""
Сравнение старой, новой (rule-based) и ML-усиленной валидации DICOM-исследований.

Пример:
    python scripts/compare_ml_validation.py --test-dir test/test_dataset_external --output test/validation_ml_comparison.json
"""

import argparse
import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from lungscan_tester import dataset_builder
from lungscan_tester.validation import validate_chest_ct_study


def compare_on_zip(zip_path: str, require_body_part_chest: bool = False, bpreg_enabled: bool = False) -> dict:
    """Сравнивает три варианта валидации для одного ZIP-архива."""
    with tempfile.TemporaryDirectory(prefix="val_cmp_") as tmpdir:
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(tmpdir)
        except Exception as e:
            return {
                "zip": os.path.basename(zip_path),
                "error": f"extract_failed:{e}",
            }

        old_info = dataset_builder.classify_study_orientation(tmpdir, max_samples=3)

        # Запускаем один раз с ML; rule-based результат хранится до ML-шага,
        # поэтому для сравнения мы эмулируем rule-based, убрав ML-переопределения.
        new_ml_info = validate_chest_ct_study(
            zip_path,
            min_slices=10,
            require_body_part_chest=require_body_part_chest,
            bpreg_enabled=bpreg_enabled,
            reject_localizer=True,
            ml_validation_enabled=True,
        )

        ml_projection = new_ml_info.get("details", {}).get("ml_projection", {})
        ml_reason = new_ml_info.get("reason", "")
        ml_overrode = ml_reason.startswith("ml_projection_invalid")

        return {
            "zip": os.path.basename(zip_path),
            "dataset": Path(zip_path).parent.name,
            # old
            "old_orientation": old_info.get("orientation"),
            "old_confidence": old_info.get("confidence"),
            "old_modality": old_info.get("modality"),
            "old_slices_count": old_info.get("slices_count"),
            # new rule-based (до ML)
            "new_valid": new_ml_info.get("valid") if not ml_overrode else True,
            "new_reason": "ok" if ml_overrode else ml_reason,
            "new_orientation": new_ml_info.get("orientation"),
            "new_is_chest": new_ml_info.get("is_chest"),
            "new_body_part": new_ml_info.get("body_part"),
            "new_slices_count": new_ml_info.get("slices_count"),
            # new + ML
            "new_ml_valid": new_ml_info.get("valid"),
            "new_ml_reason": new_ml_info.get("reason"),
            "new_ml_orientation": new_ml_info.get("orientation"),
            "new_ml_is_chest": new_ml_info.get("is_chest"),
            "new_ml_probability": ml_projection.get("ml_probability"),
            "new_ml_model_error": ml_projection.get("ml_error"),
        }


def main():
    parser = argparse.ArgumentParser(description="Сравнение валидации DICOM с ML")
    parser.add_argument(
        "--test-dirs",
        nargs="+",
        default=["test/test_dataset", "test/test_dataset_ct_lungcr", "test/test_dataset_ct_pro5", "test/test_dataset_external"],
        help="Директории с ZIP-архивами DICOM",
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
        default="test/validation_ml_comparison.json",
        help="Путь к JSON-файлу с результатами",
    )
    args = parser.parse_args()

    results = []
    for test_dir in args.test_dirs:
        td = Path(test_dir)
        if not td.is_dir():
            print(f"[WARN] Пропускаем {td}")
            continue
        zip_files = sorted([f for f in td.iterdir() if f.suffix.lower() == ".zip"])
        print(f"[INFO] {td}: {len(zip_files)} ZIP")
        for i, zp in enumerate(zip_files, 1):
            print(f"  [{i}/{len(zip_files)}] {zp.name} ...", flush=True)
            row = compare_on_zip(
                str(zp),
                require_body_part_chest=args.require_body_part_chest,
                bpreg_enabled=args.bpreg,
            )
            results.append(row)

    total = len(results)
    errors = sum(1 for r in results if "error" in r)
    old_axial = sum(1 for r in results if r.get("old_orientation") == "axial" and "error" not in r)
    new_valid = sum(1 for r in results if r.get("new_valid") is True and "error" not in r)
    new_ml_valid = sum(1 for r in results if r.get("new_ml_valid") is True and "error" not in r)

    summary = {
        "total": total,
        "errors": errors,
        "old_axial_count": old_axial,
        "new_valid_count": new_valid,
        "new_rejected_count": total - new_valid - errors,
        "new_ml_valid_count": new_ml_valid,
        "new_ml_rejected_count": total - new_ml_valid - errors,
    }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False, default=str)
    print(f"[SAVE] Результаты сохранены: {output_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
