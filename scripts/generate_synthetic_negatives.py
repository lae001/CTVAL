"""
Генерация синтетических некорректных проекций на основе корректных DICOM-признаков.

Создаёт размеченный датасет:
  label = 1  -> корректная аксиальная КТ грудной клетки
  label = 0  -> некорректная проекция / исследование

Виды искажений (каждое применяется к копии корректного примера):
  - не-аксиальная ориентация (coronal, sagittal, oblique)
  - mixed ориентация внутри серии
  - scout/localizer (1-3 среза)
  - не согласованная геометрия (разные rows/cols/spacing)
  - не монотонные позиции срезов
  - неподходящая анатомическая область (body part != chest)
  - слишком мало срезов (<10)
  - примесь не-CT модальностей
"""

import argparse
import copy
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

random.seed(42)


def make_coronal(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["dominant_orientation"] = "coronal"
    s["best_series"]["orientation_confidence"] = round(random.uniform(0.95, 1.0), 6)
    s["best_series"]["orientation_agreement"] = round(random.uniform(0.95, 1.0), 6)
    s["best_series"]["unique_orientations"] = 1
    s["best_series"]["has_oblique"] = False
    s["best_series"]["position_monotonic"] = True
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "not_axial:coronal"
    s["synthetic_type"] = "coronal_orientation"
    return s


def make_sagittal(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["dominant_orientation"] = "sagittal"
    s["best_series"]["orientation_confidence"] = round(random.uniform(0.95, 1.0), 6)
    s["best_series"]["orientation_agreement"] = round(random.uniform(0.95, 1.0), 6)
    s["best_series"]["unique_orientations"] = 1
    s["best_series"]["has_oblique"] = False
    s["best_series"]["position_monotonic"] = True
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "not_axial:sagittal"
    s["synthetic_type"] = "sagittal_orientation"
    return s


def make_oblique(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["dominant_orientation"] = "oblique"
    s["best_series"]["orientation_confidence"] = round(random.uniform(0.6, 0.92), 6)
    s["best_series"]["orientation_agreement"] = round(random.uniform(0.8, 1.0), 6)
    s["best_series"]["unique_orientations"] = 1
    s["best_series"]["has_oblique"] = True
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "not_axial:oblique"
    s["synthetic_type"] = "oblique_orientation"
    return s


def make_mixed_orientation(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["dominant_orientation"] = "mixed"
    s["best_series"]["orientation_confidence"] = round(random.uniform(0.5, 0.85), 6)
    s["best_series"]["orientation_agreement"] = round(random.uniform(0.4, 0.75), 6)
    s["best_series"]["unique_orientations"] = random.randint(2, 3)
    s["best_series"]["has_oblique"] = random.random() > 0.5
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "not_axial:mixed"
    s["synthetic_type"] = "mixed_orientation"
    return s


def make_scout(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["slices_count"] = random.randint(1, 3)
    s["best_series"]["dominant_orientation"] = random.choice(["axial", "coronal", "sagittal"])
    s["best_series"]["orientation_confidence"] = round(random.uniform(0.95, 1.0), 6)
    s["best_series"]["orientation_agreement"] = 1.0
    s["best_series"]["unique_orientations"] = 1
    s["best_series"]["has_localizer_image_type"] = True
    s["best_series"]["positions_count"] = s["best_series"]["slices_count"]
    s["best_series"]["position_monotonic"] = True
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "too_few_slices"
    s["synthetic_type"] = "scout_localizer"
    return s


def make_inconsistent_geometry(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    rows = s["best_series"].get("rows", [512])
    cols = s["best_series"].get("columns", [512])
    # Добавляем второй размер
    if rows:
        s["best_series"]["rows"] = sorted(set(rows + [rows[0] + random.choice([-64, 64])]))
    if cols:
        s["best_series"]["columns"] = sorted(set(cols + [cols[0] + random.choice([-64, 64])]))
    s["best_series"]["unique_rows_count"] = len(s["best_series"]["rows"])
    s["best_series"]["unique_columns_count"] = len(s["best_series"]["columns"])
    # pixel spacing
    ps = s["best_series"].get("pixel_spacings", [])
    if ps:
        base = ps[0]
        new_ps = [base, [round(base[0] * random.uniform(1.2, 2.0), 3), round(base[1] * random.uniform(1.2, 2.0), 3)]]
        s["best_series"]["pixel_spacings"] = new_ps
    s["best_series"]["unique_pixel_spacings_count"] = len(s["best_series"].get("pixel_spacings", [])) or 2
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "geometry_mismatch"
    s["synthetic_type"] = "inconsistent_geometry"
    return s


def make_non_monotonic(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["position_monotonic"] = False
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "geometry_mismatch:non_monotonic_positions"
    s["synthetic_type"] = "non_monotonic_positions"
    return s


def make_wrong_body_part(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["body_part"] = random.choice(["ABDOMEN", "PELVIS", "HEAD", "NECK", "LEG"])
    s["best_series"]["is_chest_body_part"] = False
    s["best_series"]["has_body_part"] = True
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "body_part_not_chest"
    s["synthetic_type"] = "wrong_body_part"
    return s


def make_too_few_slices(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["slices_count"] = random.randint(2, 9)
    s["best_series"]["positions_count"] = s["best_series"]["slices_count"]
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "too_few_slices"
    s["synthetic_type"] = "too_few_slices"
    return s


def make_non_ct_modality(fs: Dict[str, Any]) -> Dict[str, Any]:
    s = copy.deepcopy(fs)
    s["best_series"]["is_ct"] = False
    s["best_series"]["ct_slice_ratio"] = round(random.uniform(0.0, 0.5), 3)
    s["rule_based_valid"] = False
    s["rule_based_reason"] = "not_ct_modality"
    s["synthetic_type"] = "non_ct_modality"
    return s


NEGATIVE_GENERATORS = [
    make_coronal,
    make_sagittal,
    make_oblique,
    make_mixed_orientation,
    make_scout,
    make_inconsistent_geometry,
    make_non_monotonic,
    make_wrong_body_part,
    make_too_few_slices,
    make_non_ct_modality,
]


def generate_dataset(
    features_path: str,
    output_path: str,
    negatives_per_sample: int = 3,
) -> Dict[str, Any]:
    with open(features_path, encoding="utf-8") as f:
        data = json.load(f)

    positive_samples = data["features"]
    # Оставляем только успешно извлечённые
    positive_samples = [p for p in positive_samples if "best_series" in p and "error" not in p]

    records = []
    # Положительные примеры
    for p in positive_samples:
        r = copy.deepcopy(p)
        r["label"] = 1
        r["is_synthetic"] = False
        r["synthetic_type"] = "correct"
        records.append(r)
        # Data augmentation: иногда BodyPartExamined отсутствует у корректного КТ
        if random.random() < 0.35:
            aug = copy.deepcopy(p)
            aug["best_series"]["body_part"] = None
            aug["best_series"]["is_chest_body_part"] = False
            aug["best_series"]["has_body_part"] = False
            aug["label"] = 1
            aug["is_synthetic"] = True
            aug["synthetic_type"] = "correct_missing_body_part"
            records.append(aug)

    # Негативные примеры
    for p in positive_samples:
        gens = random.sample(NEGATIVE_GENERATORS, min(negatives_per_sample, len(NEGATIVE_GENERATORS)))
        for gen in gens:
            neg = gen(p)
            neg["label"] = 0
            neg["is_synthetic"] = True
            records.append(neg)

    # Перемешиваем
    random.shuffle(records)

    output = {
        "count": len(records),
        "positive_count": sum(1 for r in records if r["label"] == 1),
        "negative_count": sum(1 for r in records if r["label"] == 0),
        "synthetic_count": sum(1 for r in records if r.get("is_synthetic")),
        "records": records,
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"[SAVE] Датасет сохранён: {output_path}")
    print(f"  Всего: {output['count']}, positive: {output['positive_count']}, negative: {output['negative_count']}")
    return output


def main():
    parser = argparse.ArgumentParser(description="Генерация синтетических некорректных проекций")
    parser.add_argument("--features", default="test/dicom_features.json")
    parser.add_argument("--output", default="test/projection_labels.json")
    parser.add_argument("--negatives-per-sample", type=int, default=3)
    args = parser.parse_args()
    generate_dataset(args.features, args.output, args.negatives_per_sample)


if __name__ == "__main__":
    main()
