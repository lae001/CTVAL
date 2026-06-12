"""
Извлечение DICOM-метаданных (признаков) из тестовых ZIP-архивов.

Сохраняет JSON с признаками для каждого исследования.
Признаки используются для обучения lightweight классификатора
корректности проекции КТ грудной клетки.
"""

import argparse
import json
import math
import os
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from lungscan_tester.validation import (
    DEFAULT_ANGLE_THRESHOLD_DEG,
    _extract_dicom_entries,
    _group_by_series,
    _validate_single_series,
    _is_chest_body_part,
    get_slice_orientation,
)


def _series_features(series_entries: List[Tuple[str, Any]]) -> Dict[str, Any]:
    """Извлекает признаки из одной серии DICOM."""
    if not series_entries:
        return {}

    # Ориентация
    orientations = []
    confidences = []
    iops = []
    for _, ds in series_entries:
        iop = ds.get("ImageOrientationPatient")
        if iop is None:
            orientations.append("unknown")
            confidences.append(0.0)
            continue
        orient, conf = get_slice_orientation(iop, angle_threshold_deg=DEFAULT_ANGLE_THRESHOLD_DEG)
        orientations.append(orient)
        confidences.append(conf)
        iops.append(tuple(float(x) for x in iop))

    from collections import Counter
    valid_orientations = [o for o in orientations if o not in ("unknown", "oblique")]
    if valid_orientations:
        c = Counter(valid_orientations)
        dominant_orientation, dominant_count = c.most_common(1)[0]
        agreement = dominant_count / len(orientations)
        mean_conf = float(np.mean([conf for o, conf in zip(orientations, confidences) if o == dominant_orientation]))
    else:
        dominant_orientation = "unknown"
        agreement = 0.0
        mean_conf = 0.0

    # Геометрия
    rows = set()
    cols = set()
    spacings = set()
    thicknesses = []
    positions = []
    for _, ds in series_entries:
        rows.add(ds.get("Rows"))
        cols.add(ds.get("Columns"))
        ps = ds.get("PixelSpacing")
        if ps is not None:
            spacings.add(tuple(float(x) for x in ps))
        st = ds.get("SliceThickness")
        if st is not None:
            try:
                thicknesses.append(float(st))
            except Exception:
                pass
        ipp = ds.get("ImagePositionPatient")
        if ipp is not None:
            positions.append(tuple(float(x) for x in ipp))

    # Модальность
    modalities = Counter(str(ds.get("Modality", "UNKNOWN")).upper() for _, ds in series_entries)
    is_ct = "CT" in modalities

    # BodyPart
    body_parts = Counter()
    for _, ds in series_entries:
        bp = ds.get("BodyPartExamined")
        if bp:
            body_parts[str(bp).upper()] += 1
    most_common_bp = body_parts.most_common(1)[0][0] if body_parts else None

    # ImageType: scout/localizer
    has_localizer = False
    for _, ds in series_entries:
        image_type = ds.get("ImageType")
        if image_type:
            type_str = " ".join(str(x) for x in image_type).upper()
            if any(kw in type_str for kw in ("LOCALIZER", "SCOUT", "PROJECTION")):
                has_localizer = True
                break

    # PatientPosition
    patient_positions = Counter(str(ds.get("PatientPosition", "UNKNOWN")) for _, ds in series_entries if ds.get("PatientPosition"))
    patient_position = patient_positions.most_common(1)[0][0] if patient_positions else None

    # Монотонность позиций
    position_monotonic = False
    if len(positions) >= 2:
        diffs = np.std(positions, axis=0)
        axis = int(np.argmax(diffs))
        values = [p[axis] for p in positions]
        position_monotonic = (
            all(values[i] <= values[i + 1] + 1e-6 for i in range(len(values) - 1)) or
            all(values[i] >= values[i + 1] - 1e-6 for i in range(len(values) - 1))
        )

    return {
        "slices_count": len(series_entries),
        "dominant_orientation": dominant_orientation,
        "orientation_confidence": round(mean_conf, 6),
        "orientation_agreement": round(agreement, 6),
        "unique_orientations": len(set(orientations)),
        "has_oblique": "oblique" in orientations,
        "has_unknown_orientation": "unknown" in orientations,
        "rows": sorted(rows) if rows else [],
        "columns": sorted(cols) if cols else [],
        "unique_rows_count": len(rows),
        "unique_columns_count": len(cols),
        "pixel_spacings": [list(s) for s in sorted(spacings)] if spacings else [],
        "unique_pixel_spacings_count": len(spacings),
        "slice_thickness_mean": round(float(np.mean(thicknesses)), 4) if thicknesses else None,
        "slice_thickness_std": round(float(np.std(thicknesses)), 6) if thicknesses else None,
        "positions_count": len(positions),
        "position_monotonic": position_monotonic,
        "is_ct": is_ct,
        "ct_slice_ratio": modalities.get("CT", 0) / len(series_entries) if series_entries else 0,
        "body_part": most_common_bp,
        "is_chest_body_part": _is_chest_body_part(most_common_bp),
        "has_body_part": most_common_bp is not None,
        "has_localizer_image_type": has_localizer,
        "patient_position": patient_position,
    }


def extract_features_from_zip(zip_path: str) -> Dict[str, Any]:
    """Извлекает признаки из ZIP-архива с DICOM."""
    entries = _extract_dicom_entries(zip_path)
    groups = _group_by_series(entries)

    series_features_list = []
    for series_uid, series_entries in groups.items():
        sf = _series_features(series_entries)
        sf["series_uid"] = series_uid
        series_features_list.append(sf)

    if not series_features_list:
        return {
            "zip": os.path.basename(zip_path),
            "error": "no_dicom_files",
        }

    # Лучшая серия по числу срезов (как в validation.py)
    best_series = max(series_features_list, key=lambda s: s["slices_count"])

    # Rule-based валидация для лучшей серии
    # Найдём соответствующий series_entries
    best_series_entries = groups.get(best_series["series_uid"], [])
    validation_result = _validate_single_series(
        best_series["series_uid"],
        best_series_entries,
        min_slices=10,
        require_body_part_chest=False,
    )

    total_slices = sum(s["slices_count"] for s in series_features_list)
    valid_series_count = sum(1 for s in series_features_list if s.get("dominant_orientation") == "axial" and s["slices_count"] >= 10)

    return {
        "zip": os.path.basename(zip_path),
        "total_series_count": len(series_features_list),
        "valid_axial_series_count": valid_series_count,
        "total_slices": total_slices,
        "best_series": best_series,
        "all_series": series_features_list,
        "rule_based_valid": validation_result.get("valid", False),
        "rule_based_reason": validation_result.get("reason"),
    }


def main():
    parser = argparse.ArgumentParser(description="Извлечение DICOM-признаков из тестовых ZIP")
    parser.add_argument(
        "--test-dirs",
        nargs="+",
        default=["test/test_dataset", "test/test_dataset_ct_lungcr", "test/test_dataset_ct_pro5", "test/test_dataset_external"],
        help="Директории с ZIP-архивами",
    )
    parser.add_argument(
        "--output",
        default="test/dicom_features.json",
        help="Путь к JSON-файлу с признаками",
    )
    args = parser.parse_args()

    all_features = []
    for test_dir in args.test_dirs:
        td = Path(test_dir)
        if not td.is_dir():
            print(f"[WARN] Пропускаем {td}")
            continue
        zip_files = sorted([f for f in td.iterdir() if f.suffix.lower() == ".zip"])
        print(f"[INFO] {td}: {len(zip_files)} ZIP")
        for i, zp in enumerate(zip_files, 1):
            print(f"  [{i}/{len(zip_files)}] {zp.name}", flush=True)
            try:
                features = extract_features_from_zip(str(zp))
                features["dataset"] = td.name
                all_features.append(features)
            except Exception as e:
                print(f"  [ERROR] {zp.name}: {e}")
                all_features.append({"zip": zp.name, "dataset": td.name, "error": str(e)})

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({"count": len(all_features), "features": all_features}, f, indent=2, ensure_ascii=False, default=str)
    print(f"[SAVE] Признаки сохранены: {output_path}")


if __name__ == "__main__":
    main()
