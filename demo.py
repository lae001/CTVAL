"""
Демонстрация работы CTVAL на синтетических DICOM-файлах.

Создаёт набор тестовых папок в demo_data/ и запускает на них
validate_chest_ct_study с включённым ML-валидатором.
"""

import os
import shutil
from pathlib import Path

import numpy as np
import pydicom
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from lungscan_tester.validation import validate_chest_ct_study

DEMO_DIR = Path("demo_data")


def _base_dataset() -> pydicom.Dataset:
    """Базовый DICOM-заголовок."""
    ds = pydicom.Dataset()
    ds.PatientName = "Demo Patient"
    ds.PatientID = "DEMO001"
    ds.StudyInstanceUID = generate_uid()
    ds.SeriesInstanceUID = generate_uid()
    ds.FrameOfReferenceUID = generate_uid()
    ds.Modality = "CT"
    ds.BodyPartExamined = "CHEST"
    ds.PatientPosition = "HFS"
    ds.Rows = 512
    ds.Columns = 512
    ds.PixelSpacing = [0.732, 0.732]
    ds.SliceThickness = 1.25
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.PixelRepresentation = 0
    ds.is_little_endian = True
    ds.is_implicit_VR = False
    ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
    ds.file_meta = pydicom.dataset.FileMetaDataset()
    ds.file_meta.MediaStorageSOPClassUID = ds.SOPClassUID
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    return ds


def _write_slice(folder: Path, index: int, ds: pydicom.Dataset) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    out = ds.copy()
    out.SOPInstanceUID = generate_uid()
    out.InstanceNumber = index + 1
    # случайный серый шум
    img = np.random.randint(0, 500, size=(ds.Rows, ds.Columns), dtype=np.uint16)
    out.PixelData = img.tobytes()
    out.save_as(
        folder / f"slice_{index:03d}.dcm",
        write_like_original=False,
    )


def make_axial_ct(out_dir: Path, n_slices: int = 300) -> None:
    """Корректная аксиальная КТ грудной клетки + scout серия."""
    ds = _base_dataset()
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for i in range(n_slices):
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 1.25]
        _write_slice(out_dir, i, ds)

    # Добавляем scout серию (как в реальных данных)
    scout = _base_dataset()
    scout.SeriesInstanceUID = generate_uid()
    scout.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
    scout.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    scout.ImagePositionPatient = [0.0, 0.0, 0.0]
    _write_slice(out_dir, 0, scout)


def make_coronal_ct(out_dir: Path, n_slices: int = 300) -> None:
    """Корональная ориентация — должна быть отклонена."""
    ds = _base_dataset()
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    for i in range(n_slices):
        ds.ImagePositionPatient = [0.0, float(i) * 1.25, 0.0]
        _write_slice(out_dir, i, ds)


def make_sagittal_ct(out_dir: Path, n_slices: int = 300) -> None:
    """Сагиттальная ориентация — должна быть отклонена."""
    ds = _base_dataset()
    ds.ImageOrientationPatient = [0.0, 1.0, 0.0, 0.0, 0.0, -1.0]
    for i in range(n_slices):
        ds.ImagePositionPatient = [float(i) * 1.25, 0.0, 0.0]
        _write_slice(out_dir, i, ds)


def make_xray(out_dir: Path) -> None:
    """Рентгенография — должна быть отклонена по модальности."""
    ds = _base_dataset()
    ds.Modality = "DX"
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    _write_slice(out_dir, 0, ds)


def make_mri(out_dir: Path, n_slices: int = 120) -> None:
    """МРТ — должна быть отклонена по модальности."""
    ds = _base_dataset()
    ds.Modality = "MR"
    ds.BodyPartExamined = "HEAD"
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for i in range(n_slices):
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 1.25]
        _write_slice(out_dir, i, ds)


def make_scout(out_dir: Path) -> None:
    """Scout/localizer — должен быть отклонён по ImageType."""
    ds = _base_dataset()
    ds.ImageType = ["ORIGINAL", "PRIMARY", "LOCALIZER"]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.0, -1.0]
    ds.ImagePositionPatient = [0.0, 0.0, 0.0]
    _write_slice(out_dir, 0, ds)


def make_few_slices(out_dir: Path, n_slices: int = 5) -> None:
    """Мало срезов — должно быть отклонено."""
    ds = _base_dataset()
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    for i in range(n_slices):
        ds.ImagePositionPatient = [0.0, 0.0, float(i) * 1.25]
        _write_slice(out_dir, i, ds)


def make_oblique_ct(out_dir: Path, n_slices: int = 120) -> None:
    """Наклонная плоскость 45° — должна быть отклонена."""
    ds = _base_dataset()
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 0.7071, -0.7071]
    for i in range(n_slices):
        ds.ImagePositionPatient = [0.0, float(i) * 1.0, -float(i) * 1.0]
        _write_slice(out_dir, i, ds)


CASES = [
    ("valid_ct", make_axial_ct, True),
    ("coronal_ct", make_coronal_ct, False),
    ("sagittal_ct", make_sagittal_ct, False),
    ("oblique_ct", make_oblique_ct, False),
    ("xray", make_xray, False),
    ("mri", make_mri, False),
    ("scout", make_scout, False),
    ("few_slices", make_few_slices, False),
]


def main():
    if DEMO_DIR.exists():
        shutil.rmtree(DEMO_DIR)
    DEMO_DIR.mkdir()

    print("=" * 90)
    print("CTVAL demo: синтетические DICOM и валидация с ML-валидатором")
    print("=" * 90)

    rows = []
    for name, maker, expected in CASES:
        folder = DEMO_DIR / name
        maker(folder)
        res = validate_chest_ct_study(folder, ml_validation_enabled=True)
        ml = res.get("details", {}).get("ml_projection", {})
        ml_prob = ml.get("ml_probability", "-")
        ml_valid = ml.get("ml_valid", "-")
        ok = "OK" if res["valid"] == expected else "FAIL"
        rows.append((name, expected, res["valid"], res["reason"], res["orientation"], res["modality"], ml_prob, ml_valid, ok))
        print(f"[{ok}] {name:20s} expected={expected!s:5} got={res['valid']!s:5} | reason={res['reason']}")

    print("\n" + "=" * 90)
    print("Сводная таблица")
    print("=" * 90)
    print(f"{'case':<20} {'expected':<10} {'actual':<10} {'reason':<35} {'orientation':<12} {'modality':<8} {'ml_prob':<10} {'ml_valid':<10}")
    print("-" * 90)
    for name, expected, actual, reason, orient, modality, ml_prob, ml_valid, ok in rows:
        print(f"{name:<20} {str(expected):<10} {str(actual):<10} {reason:<35} {orient or '-':<12} {modality or '-':<8} {str(ml_prob):<10} {str(ml_valid):<10}")

    print("\n" + "=" * 90)
    correct = sum(1 for _, expected, actual, *_ in rows if expected == actual)
    print(f"Корректно классифицировано: {correct}/{len(rows)}")


if __name__ == "__main__":
    main()
