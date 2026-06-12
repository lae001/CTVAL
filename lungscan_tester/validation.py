"""
Улучшенная валидация DICOM-исследований для КТ грудной клетки.

Поддерживает:
  - группировку по SeriesInstanceUID (игнорирование scout/localizer);
  - векторное определение аксиальности по ImageOrientationPatient;
  - проверку согласованности серии (размеры, spacing, IOP, позиции);
  - проверку BodyPartExamined;
  - опциональную проверку через BodyPartRegression (bpreg);
  - фильтрацию по минимальному числу срезов.
"""

from __future__ import annotations

import io
import math
import os
import zipfile
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import pydicom


# Анатомические области, которые считаем грудной клеткой.
CHEST_BODY_PART_KEYWORDS = {
    "CHEST",
    "THORAX",
    "THORACIC",
    "LUNG",
    "LUNGS",
    "PULMONARY",
    "CHEST/ABDOMEN",
    "CHEST_ABDOMEN",
    "CT CHEST",
    "CTCHEST",
}

DEFAULT_MIN_SLICES = 10
DEFAULT_MIN_ORIENTATION_AGREEMENT = 0.8
DEFAULT_ANGLE_THRESHOLD_DEG = 20.0


def _is_chest_body_part(value: Optional[str]) -> bool:
    if not value:
        return False
    tokens = set(value.upper().replace("/", " ").replace("_", " ").replace("-", " ").split())
    return not tokens.isdisjoint(CHEST_BODY_PART_KEYWORDS)


def _read_header(file_source: Any) -> Optional[pydicom.Dataset]:
    """Читает DICOM-заголовок из пути, bytes или файлового объекта."""
    tags = [
        pydicom.tag.Tag("Modality"),
        pydicom.tag.Tag("SeriesInstanceUID"),
        pydicom.tag.Tag("ImageOrientationPatient"),
        pydicom.tag.Tag("ImagePositionPatient"),
        pydicom.tag.Tag("BodyPartExamined"),
        pydicom.tag.Tag("Rows"),
        pydicom.tag.Tag("Columns"),
        pydicom.tag.Tag("PixelSpacing"),
        pydicom.tag.Tag("SliceThickness"),
        pydicom.tag.Tag("ImageType"),
        pydicom.tag.Tag("PatientPosition"),
        pydicom.tag.Tag("InstanceNumber"),
        pydicom.tag.Tag("SOPClassUID"),
    ]
    try:
        if isinstance(file_source, (str, os.PathLike)):
            return pydicom.dcmread(_long_path(str(file_source)), stop_before_pixels=True, specific_tags=tags)
        if isinstance(file_source, bytes):
            return pydicom.dcmread(io.BytesIO(file_source), stop_before_pixels=True, specific_tags=tags)
        return None
    except Exception:
        return None


def _long_path(path: str) -> str:
    """Return absolute path with Windows long-path prefix (\\?\\)."""
    if os.name != "nt":
        return os.path.abspath(path)
    abs_path = os.path.abspath(path)
    prefix = "\\\\?\\"
    unc_prefix = "\\\\?\\UNC" + "\\"
    if abs_path.startswith(prefix):
        return abs_path
    if abs_path.startswith("\\\\"):
        return unc_prefix + abs_path.lstrip("\\\\")
    return prefix + abs_path


def is_dicom_file(path: str) -> bool:
    """Быстрая проверка DICOM по магическим байтам."""
    try:
        with open(_long_path(path), "rb") as f:
            header = f.read(132)
        if len(header) < 132:
            return False
        return header[128:132] == b"DICM"
    except Exception:
        return False


def get_slice_orientation(
    iop: Iterable[float], angle_threshold_deg: float = DEFAULT_ANGLE_THRESHOLD_DEG
) -> Tuple[str, float]:
    """
    Определяет ориентацию среза по ImageOrientationPatient.

    Возвращает (orientation, confidence), где confidence — максимальный
    косинус угла между нормалью среза и одной из осей пациента (LPS).
    """
    iop = [float(x) for x in iop]
    if len(iop) < 6:
        return "unknown", 0.0

    row = np.array(iop[:3], dtype=float)
    col = np.array(iop[3:6], dtype=float)
    normal = np.cross(row, col)
    norm_len = np.linalg.norm(normal)
    if norm_len < 1e-6:
        return "unknown", 0.0
    normal = normal / norm_len

    axes = {
        "axial": np.array([0.0, 0.0, 1.0]),
        "coronal": np.array([0.0, 1.0, 0.0]),
        "sagittal": np.array([1.0, 0.0, 0.0]),
    }
    cosines = {name: abs(float(np.dot(normal, axis))) for name, axis in axes.items()}
    best = max(cosines, key=cosines.get)
    confidence = cosines[best]

    if confidence < math.cos(math.radians(angle_threshold_deg)):
        return "oblique", confidence
    return best, confidence


def _get_body_part(ds: pydicom.Dataset) -> Optional[str]:
    """Извлекает BodyPartExamined."""
    bp = ds.get("BodyPartExamined")
    return str(bp) if bp else None


def _extract_dicom_entries(
    source: str, max_samples: Optional[int] = None
) -> List[Tuple[str, Optional[pydicom.Dataset]]]:
    """Извлекает пары (имя_файла, заголовок) из директории или ZIP-архива."""
    entries: List[Tuple[str, Optional[pydicom.Dataset]]] = []

    if os.path.isdir(source):
        files_seen = 0
        for root, _, files in os.walk(_long_path(source)):
            for f in sorted(files):
                fp = os.path.join(root, f)
                if not is_dicom_file(fp):
                    continue
                ds = _read_header(fp)
                if ds is not None:
                    entries.append((fp, ds))
                    files_seen += 1
                    if max_samples and files_seen >= max_samples:
                        break
            if max_samples and files_seen >= max_samples:
                break
        return entries

    if os.path.isfile(source) and source.lower().endswith(".zip"):
        with zipfile.ZipFile(source, "r") as zf:
            names = sorted([n for n in zf.namelist() if not n.endswith("/")])
            files_seen = 0
            for name in names:
                try:
                    with zf.open(name) as zf_file:
                        header = zf_file.read(132)
                except Exception:
                    continue
                if len(header) < 132 or header[128:132] != b"DICM":
                    continue
                try:
                    data = zf.read(name)
                    ds = _read_header(data)
                    if ds is not None:
                        entries.append((name, ds))
                        files_seen += 1
                        if max_samples and files_seen >= max_samples:
                            break
                except Exception:
                    continue
        return entries

    return []


def _group_by_series(
    entries: List[Tuple[str, Optional[pydicom.Dataset]]]
) -> Dict[str, List[Tuple[str, pydicom.Dataset]]]:
    """Группирует срезы по SeriesInstanceUID."""
    groups: Dict[str, List[Tuple[str, pydicom.Dataset]]] = {}
    for name, ds in entries:
        if ds is None:
            continue
        series_uid = str(ds.get("SeriesInstanceUID", "UNKNOWN"))
        groups.setdefault(series_uid, []).append((name, ds))
    return groups


def _classify_series_orientation(
    series_entries: List[Tuple[str, pydicom.Dataset]],
    angle_threshold_deg: float = DEFAULT_ANGLE_THRESHOLD_DEG,
    min_agreement: float = DEFAULT_MIN_ORIENTATION_AGREEMENT,
) -> Dict[str, Any]:
    """Определяет ориентацию одной серии."""
    orientations = []
    confidences = []
    iops = []
    for _, ds in series_entries:
        iop = ds.get("ImageOrientationPatient")
        if iop is None:
            orientations.append("unknown")
            confidences.append(0.0)
            continue
        orient, conf = get_slice_orientation(iop, angle_threshold_deg=angle_threshold_deg)
        orientations.append(orient)
        confidences.append(conf)
        iops.append(tuple(float(x) for x in iop))

    valid_orientations = [o for o in orientations if o not in ("unknown", "oblique")]
    if not valid_orientations:
        return {
            "orientation": None,
            "confidence": 0.0,
            "agreement": 0.0,
            "reason": "no_iop",
            "orientations_distribution": dict(Counter(orientations)),
        }

    c = Counter(valid_orientations)
    orientation, count = c.most_common(1)[0]
    agreement = count / len(orientations)
    mean_conf = float(np.mean([conf for o, conf in zip(orientations, confidences) if o == orientation]))

    if len(set(iops)) > 1:
        orientation = "mixed"
        reason = "inconsistent_iop"
    elif agreement < min_agreement:
        orientation = "mixed"
        reason = "low_agreement"
    else:
        reason = "ok"

    return {
        "orientation": orientation,
        "confidence": round(mean_conf, 4),
        "agreement": round(agreement, 4),
        "reason": reason,
        "orientations_distribution": dict(Counter(orientations)),
    }


def _validate_series_geometry(
    series_entries: List[Tuple[str, pydicom.Dataset]]
) -> Dict[str, Any]:
    """Проверяет геометрическую согласованность одной серии."""
    if not series_entries:
        return {"valid": False, "reason": "empty_series"}

    rows = set()
    cols = set()
    spacings = set()
    iops = set()
    thicknesses: List[float] = []
    positions: List[Tuple[str, Tuple[float, float, float], Optional[int]]] = []

    for name, ds in series_entries:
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
        iop = ds.get("ImageOrientationPatient")
        if iop is not None:
            iops.add(tuple(float(x) for x in iop))
        ipp = ds.get("ImagePositionPatient")
        inn = ds.get("InstanceNumber")
        if ipp is not None:
            try:
                inn_int = int(inn) if inn is not None else None
            except Exception:
                inn_int = None
            positions.append((name, tuple(float(x) for x in ipp), inn_int))

    issues = []
    if len(rows) > 1:
        issues.append(f"mixed_rows:{rows}")
    if len(cols) > 1:
        issues.append(f"mixed_columns:{cols}")
    if len(spacings) > 1:
        issues.append(f"mixed_pixel_spacing:{spacings}")
    if len(iops) > 1:
        issues.append("mixed_iop")

    position_monotonic_axis: Optional[int] = None
    if len(positions) >= 2:
        # Сортируем по InstanceNumber, если он доступен для всех
        if all(p[2] is not None for p in positions):
            positions.sort(key=lambda x: x[2])
        else:
            diffs = np.std([p[1] for p in positions], axis=0)
            axis = int(np.argmax(diffs))
            positions.sort(key=lambda x: x[1][axis])

        diffs = np.std([p[1] for p in positions], axis=0)
        axis = int(np.argmax(diffs))
        values = [p[1][axis] for p in positions]
        monotonic = all(values[i] <= values[i + 1] + 1e-6 for i in range(len(values) - 1)) or \
                    all(values[i] >= values[i + 1] - 1e-6 for i in range(len(values) - 1))
        if not monotonic:
            issues.append(f"non_monotonic_positions_axis_{axis}")
        else:
            position_monotonic_axis = axis

    return {
        "valid": len(issues) == 0,
        "reason": ";".join(issues) if issues else "ok",
        "rows": list(rows),
        "columns": list(cols),
        "pixel_spacings": list(spacings),
        "slice_thickness_mean": round(float(np.mean(thicknesses)), 4) if thicknesses else None,
        "slice_thickness_std": round(float(np.std(thicknesses)), 6) if thicknesses else None,
        "position_monotonic_axis": position_monotonic_axis,
        "positions_count": len(positions),
    }


def _validate_single_series(
    series_uid: str,
    series_entries: List[Tuple[str, pydicom.Dataset]],
    min_slices: int = DEFAULT_MIN_SLICES,
    require_body_part_chest: bool = False,
    bpreg_enabled: bool = False,
    angle_threshold_deg: float = DEFAULT_ANGLE_THRESHOLD_DEG,
    min_orientation_agreement: float = DEFAULT_MIN_ORIENTATION_AGREEMENT,
    reject_localizer: bool = True,
) -> Dict[str, Any]:
    """Валидирует одну серию."""
    result: Dict[str, Any] = {
        "series_uid": series_uid,
        "valid": False,
        "reason": None,
        "orientation": None,
        "is_chest": None,
        "body_part": None,
        "modality": None,
        "slices_count": len(series_entries),
        "details": {},
    }

    # Модальность
    modalities = Counter(str(ds.get("Modality", "UNKNOWN")).upper() for _, ds in series_entries)
    result["modality"] = ",".join(sorted(modalities.keys()))
    if "CT" not in modalities:
        result["reason"] = f"not_ct_modality:{result['modality']}"
        return result

    # ImageType: отбраковываем scout/localizer
    has_localizer = False
    localizer_ratio = 0.0
    if reject_localizer:
        localizer_count = 0
        for _, ds in series_entries:
            image_type = ds.get("ImageType")
            if image_type:
                type_str = " ".join(str(x) for x in image_type).upper()
                if any(kw in type_str for kw in ("LOCALIZER", "SCOUT", "PROJECTION")):
                    localizer_count += 1
        localizer_ratio = localizer_count / len(series_entries)
        has_localizer = localizer_ratio >= 0.5
    result["details"]["has_localizer_image_type"] = has_localizer
    result["details"]["localizer_ratio"] = round(localizer_ratio, 4)
    if has_localizer:
        result["reason"] = "localizer_scout_series"
        result["orientation"] = "localizer"
        return result

    # Ориентация
    orient_info = _classify_series_orientation(
        series_entries,
        angle_threshold_deg=angle_threshold_deg,
        min_agreement=min_orientation_agreement,
    )
    result["orientation"] = orient_info["orientation"]
    result["details"]["orientation"] = orient_info
    if orient_info["orientation"] != "axial":
        result["reason"] = f"not_axial:{orient_info['orientation']}"
        return result

    # Геометрия
    geom = _validate_series_geometry(series_entries)
    result["details"]["geometry"] = geom
    if not geom["valid"]:
        result["reason"] = f"geometry_mismatch:{geom['reason']}"
        return result

    # Минимальное число срезов
    if len(series_entries) < min_slices:
        result["reason"] = f"too_few_slices:{len(series_entries)}<{min_slices}"
        return result

    # PatientPosition
    patient_positions = Counter()
    for _, ds in series_entries:
        pp = ds.get("PatientPosition")
        if pp:
            patient_positions[str(pp)] += 1
    if patient_positions:
        result["details"]["patient_position"] = patient_positions.most_common(1)[0][0]

    # BodyPartExamined
    body_parts = Counter()
    for _, ds in series_entries:
        bp = _get_body_part(ds)
        if bp:
            body_parts[bp.upper()] += 1
    result["details"]["body_parts_distribution"] = dict(body_parts)
    if body_parts:
        most_common = body_parts.most_common(1)[0][0]
        result["body_part"] = most_common
        result["is_chest"] = _is_chest_body_part(most_common)
        if require_body_part_chest and not result["is_chest"]:
            result["reason"] = f"body_part_not_chest:{most_common}"
            return result
    else:
        if require_body_part_chest:
            result["reason"] = "missing_body_part_examined"
            return result

    # BodyPartRegression
    if bpreg_enabled:
        # bpreg требует полного тома, поэтому здесь упрощённо пропускаем
        result["details"]["bpreg"] = {"available": False, "note": "per-series bpreg not implemented"}

    result["valid"] = True
    result["reason"] = "ok"
    return result


def classify_study_orientation(
    source: str,
    max_samples: int = 10,
    angle_threshold_deg: float = DEFAULT_ANGLE_THRESHOLD_DEG,
    min_agreement: float = DEFAULT_MIN_ORIENTATION_AGREEMENT,
) -> Dict[str, Any]:
    """Улучшенное определение ориентации исследования (по основной серии)."""
    entries = _extract_dicom_entries(source, max_samples=max_samples * 5)
    if not entries:
        return {
            "orientation": None,
            "confidence": 0.0,
            "agreement": 0.0,
            "modality": None,
            "slices_count": 0,
            "reason": "no_dicom_files",
        }

    groups = _group_by_series(entries)
    # выбираем серию с наибольшим числом срезов
    main_series = max(groups.items(), key=lambda kv: len(kv[1]))[1]

    orient_info = _classify_series_orientation(
        main_series[:max_samples] if max_samples else main_series,
        angle_threshold_deg=angle_threshold_deg,
        min_agreement=min_agreement,
    )
    modalities = Counter(str(ds.get("Modality", "UNKNOWN")).upper() for _, ds in main_series)
    orient_info["modality"] = ",".join(sorted(modalities.keys()))
    orient_info["slices_count"] = len(main_series)
    return orient_info


def validate_chest_ct_study(
    source: str,
    min_slices: int = DEFAULT_MIN_SLICES,
    require_body_part_chest: bool = False,
    bpreg_enabled: bool = False,
    angle_threshold_deg: float = DEFAULT_ANGLE_THRESHOLD_DEG,
    min_orientation_agreement: float = DEFAULT_MIN_ORIENTATION_AGREEMENT,
    ml_validation_enabled: bool = False,
    reject_localizer: bool = True,
) -> Dict[str, Any]:
    """
    Главная функция валидации исследования.

    Группирует срезы по SeriesInstanceUID, валидирует каждую серию и
    возвращает результат для лучшей серии (максимальное число срезов среди
    прошедших валидацию, либо просто максимальное число срезов).
    """
    result: Dict[str, Any] = {
        "source": source,
        "valid": False,
        "reason": None,
        "orientation": None,
        "is_chest": None,
        "body_part": None,
        "modality": None,
        "slices_count": 0,
        "details": {},
    }

    entries = _extract_dicom_entries(source)
    if not entries:
        result["reason"] = "no_dicom_files"
        return result

    groups = _group_by_series(entries)
    series_results: List[Dict[str, Any]] = []
    for series_uid, series_entries in groups.items():
        sr = _validate_single_series(
            series_uid,
            series_entries,
            min_slices=min_slices,
            require_body_part_chest=require_body_part_chest,
            bpreg_enabled=False,  # bpreg применяется к целому тому, не к серии
            angle_threshold_deg=angle_threshold_deg,
            min_orientation_agreement=min_orientation_agreement,
            reject_localizer=reject_localizer,
        )
        series_results.append(sr)

    result["details"]["series_count"] = len(series_results)
    result["details"]["series_results"] = series_results

    # Выбираем лучшую серию:
    # 1) среди валидных с BodyPartExamined=CHEST — с максимальным числом срезов;
    # 2) среди всех валидных — с максимальным числом срезов;
    # 3) иначе — среди всех серий с максимальным числом срезов.
    valid_series = [sr for sr in series_results if sr["valid"]]
    chest_valid = [sr for sr in valid_series if sr.get("is_chest") is True]
    if chest_valid:
        best = max(chest_valid, key=lambda sr: sr["slices_count"])
    elif valid_series:
        best = max(valid_series, key=lambda sr: sr["slices_count"])
    else:
        best = max(series_results, key=lambda sr: sr["slices_count"])

    result.update({
        "valid": best["valid"],
        "reason": best["reason"],
        "orientation": best["orientation"],
        "is_chest": best["is_chest"],
        "body_part": best["body_part"],
        "modality": best["modality"],
        "slices_count": best["slices_count"],
        "best_series_uid": best["series_uid"],
    })

    # Опциональная ML-проверка корректности проекции
    if ml_validation_enabled:
        try:
            from .projection_model import predict_projection_validity
            ml_result = predict_projection_validity(result)
            result["details"]["ml_projection"] = ml_result
            # Если rule-based сказал valid, а ML сказал invalid — отклоняем
            if result["valid"] and not ml_result.get("ml_valid", True):
                result["valid"] = False
                result["reason"] = f"ml_projection_invalid:{ml_result.get('ml_probability', 0)}"
        except Exception as e:
            result["details"]["ml_projection"] = {"available": False, "error": str(e)}

    # Опциональная проверка bpreg по всему тому
    if bpreg_enabled:
        bpreg_result = _check_bpreg(source)
        result["details"]["bpreg"] = bpreg_result
        if result["valid"] and not bpreg_result.get("has_chest", True):
            result["valid"] = False
            result["reason"] = "bpreg_no_chest_region"

    return result


def _check_bpreg(source: str) -> Dict[str, Any]:
    """Опциональная проверка через BodyPartRegression (bpreg)."""
    try:
        from bpreg.scripts.bpreg_inference import InferenceModel  # type: ignore
    except Exception as e:
        return {"available": False, "error": str(e), "has_chest": True}

    import shutil
    import tempfile

    tmpdir = tempfile.mkdtemp(prefix="bpreg_")
    try:
        nifti_path = _convert_to_nifti(source, tmpdir)
        if not nifti_path or not os.path.exists(nifti_path):
            return {"available": True, "converted": False, "has_chest": True}

        model = InferenceModel(gpu=0)
        bpreg_json = model.nifti2json(nifti_path, save_json=False)
        tag = bpreg_json.get("body part examined tag", "")
        has_chest = "CHEST" in tag.upper() if isinstance(tag, str) else True
        return {
            "available": True,
            "converted": True,
            "has_chest": has_chest,
            "body_part_examined_tag": tag,
            "valid_z_spacing": bool(bpreg_json.get("valid z-spacing", True)),
            "z_spacing_ratio": bpreg_json.get("slope ratio"),
        }
    except Exception as e:
        return {"available": True, "error": str(e), "has_chest": True}
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def _convert_to_nifti(source: str, output_dir: str) -> Optional[str]:
    """Конвертирует DICOM-директорию или ZIP в NIfTI."""
    try:
        import dicom2nifti
    except Exception as e:
        return None

    if os.path.isdir(source):
        try:
            dicom2nifti.convert_directory(_long_path(source), output_dir)
            nii_files = [f for f in os.listdir(output_dir) if f.endswith(".nii") or f.endswith(".nii.gz")]
            return os.path.join(output_dir, nii_files[0]) if nii_files else None
        except Exception:
            return None

    if source.lower().endswith(".zip"):
        import tempfile

        extract_dir = tempfile.mkdtemp(dir=output_dir)
        with zipfile.ZipFile(source, "r") as zf:
            zf.extractall(extract_dir)
        dicom_dir = extract_dir
        for root, dirs, files in os.walk(extract_dir):
            if any(f.endswith(".dcm") for f in files):
                dicom_dir = root
                break
        try:
            dicom2nifti.convert_directory(dicom_dir, output_dir)
            nii_files = [f for f in os.listdir(output_dir) if f.endswith(".nii") or f.endswith(".nii.gz")]
            return os.path.join(output_dir, nii_files[0]) if nii_files else None
        except Exception:
            return None

    return None
