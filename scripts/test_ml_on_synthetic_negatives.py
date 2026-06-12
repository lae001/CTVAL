"""
Проверка ML-валидатора на синтетических некорректных проекциях.

Берёт реальные корректные ZIP, искажает validation_result,
и проверяет, что ML-валидатор отклоняет искажённые варианты.
"""

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lungscan_tester.validation import validate_chest_ct_study
from lungscan_tester.projection_model import get_validator


def _distort_orientation(val_result: dict, orientation: str) -> dict:
    """Меняет ориентацию всех серий на заданную."""
    r = copy.deepcopy(val_result)
    r["orientation"] = orientation
    sr = r["details"]["series_results"]
    for s in sr:
        s["orientation"] = orientation
        s["details"]["orientation"]["orientation"] = orientation
        s["valid"] = (orientation == "axial")
        if orientation != "axial":
            s["reason"] = f"not_axial:{orientation}"
    r["valid"] = (orientation == "axial")
    r["reason"] = "ok" if orientation == "axial" else f"not_axial:{orientation}"
    return r


def _distort_scout(val_result: dict) -> dict:
    """Делает все серии scout (1-3 среза)."""
    r = copy.deepcopy(val_result)
    sr = r["details"]["series_results"]
    for s in sr:
        s["slices_count"] = 2
        s["details"]["geometry"]["positions_count"] = 2
        s["details"]["has_localizer_image_type"] = True
        s["details"]["localizer_ratio"] = 1.0
        s["valid"] = False
        s["reason"] = "localizer_scout_series"
    r["slices_count"] = 2
    r["valid"] = False
    r["reason"] = "localizer_scout_series"
    return r


def _distort_too_few(val_result: dict) -> dict:
    """Уменьшает число срезов всех серий до 5."""
    r = copy.deepcopy(val_result)
    sr = r["details"]["series_results"]
    for s in sr:
        s["slices_count"] = 5
        s["details"]["geometry"]["positions_count"] = 5
        s["valid"] = False
        s["reason"] = "too_few_slices:5<10"
    r["slices_count"] = 5
    r["valid"] = False
    r["reason"] = "too_few_slices:5<10"
    return r


def _distort_wrong_body_part(val_result: dict) -> dict:
    """Меняет BodyPartExamined на ABDOMEN у всех серий."""
    r = copy.deepcopy(val_result)
    sr = r["details"]["series_results"]
    for s in sr:
        s["body_part"] = "ABDOMEN"
        s["is_chest"] = False
        s["details"]["body_parts_distribution"] = {"ABDOMEN": s["slices_count"]}
    r["body_part"] = "ABDOMEN"
    r["is_chest"] = False
    return r


def _distort_non_monotonic(val_result: dict) -> dict:
    """Делает позиции не монотонными у всех серий."""
    r = copy.deepcopy(val_result)
    sr = r["details"]["series_results"]
    for s in sr:
        s["details"]["geometry"]["position_monotonic_axis"] = None
        s["valid"] = False
        s["reason"] = "geometry_mismatch:non_monotonic_positions_axis_2"
    r["valid"] = False
    r["reason"] = "geometry_mismatch:non_monotonic_positions_axis_2"
    return r


DISTORTIONS = [
    ("coronal_orientation", lambda v: _distort_orientation(v, "coronal")),
    ("sagittal_orientation", lambda v: _distort_orientation(v, "sagittal")),
    ("oblique_orientation", lambda v: _distort_orientation(v, "oblique")),
    ("scout_localizer", _distort_scout),
    ("too_few_slices", _distort_too_few),
    ("wrong_body_part", _distort_wrong_body_part),
    ("non_monotonic_positions", _distort_non_monotonic),
]


def main():
    test_zips = [
        "test/test_dataset/1.2.643.5.1.13.13.12.2.77.8252.04001514010303081003041204130300.zip",
        "test/test_dataset_ct_lungcr/1.2.643.5.1.13.13.12.2.77.8252.00060202040815091514020315000411.zip",
        "test/test_dataset_external/1.2.392.200036.9116.2.5.1.37.2418751697.1586579724.429457.zip",
    ]

    validator = get_validator()
    results = []

    for zip_path in test_zips:
        print(f"\n[INFO] Testing on {zip_path}")
        base = validate_chest_ct_study(zip_path, ml_validation_enabled=False, reject_localizer=True)
        base_ml = validator.predict(base)
        print(f"  base ML probability: {base_ml['ml_probability']}, valid: {base_ml['ml_valid']}")

        for name, distort_fn in DISTORTIONS:
            distorted = distort_fn(base)
            pred = validator.predict(distorted)
            row = {
                "zip": Path(zip_path).name,
                "distortion": name,
                "ml_probability": pred["ml_probability"],
                "ml_valid": pred["ml_valid"],
                "expected_valid": False,
            }
            results.append(row)
            status = "OK" if not pred["ml_valid"] else "FAIL"
            print(f"  {name}: prob={pred['ml_probability']}, valid={pred['ml_valid']} [{status}]")

    correct = sum(1 for r in results if r["ml_valid"] == r["expected_valid"])
    total = len(results)
    summary = {"total": total, "correct": correct, "accuracy": round(correct / total, 4)}

    output_path = Path("test/ml_synthetic_negative_test.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2, ensure_ascii=False)
    print(f"\n[SAVE] {output_path}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
