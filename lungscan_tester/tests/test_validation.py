"""Pytest-тесты для улучшенной DICOM-валидации."""

import os
import zipfile

import numpy as np
import pytest

from lungscan_tester import validation


@pytest.fixture
def valid_chest_zip():
    """Валидный аксиальный КТ-zip из внешнего датасета."""
    path = "test/test_dataset_external/1.2.392.200036.9116.2.5.1.37.2418751697.1586579724.429457.zip"
    if not os.path.exists(path):
        pytest.skip("Отсутствует тестовый ZIP")
    return path


@pytest.fixture
def cr_study_dir():
    """Папка с рентгеном (CR), которую нужно отклонять."""
    root = "CT/CT_PRO10"
    if not os.path.isdir(root):
        pytest.skip("Отсутствует CT/CT_PRO10")
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if os.path.isdir(path):
            return path
    pytest.skip("Нет подпапок в CT/CT_PRO10")


def test_get_slice_orientation_axial():
    """Стандартный аксиальный IOP определяется как axial."""
    orient, conf = validation.get_slice_orientation([1, 0, 0, 0, 1, 0])
    assert orient == "axial"
    assert conf == pytest.approx(1.0)


def test_get_slice_orientation_coronal():
    """Стандартный коронарный IOP определяется как coronal."""
    orient, conf = validation.get_slice_orientation([1, 0, 0, 0, 0, -1])
    assert orient == "coronal"
    assert conf == pytest.approx(1.0)


def test_get_slice_orientation_sagittal():
    """Стандартный сагиттальный IOP определяется как sagittal."""
    orient, conf = validation.get_slice_orientation([0, 1, 0, 0, 0, -1])
    assert orient == "sagittal"
    assert conf == pytest.approx(1.0)


def test_get_slice_orientation_oblique():
    """Наклонная плоскость помечается как oblique."""
    # 45° между axial и coronal
    orient, conf = validation.get_slice_orientation(
        [1, 0, 0, 0, 0.7071, -0.7071]
    )
    assert orient == "oblique"


def test_validate_chest_ct_study_passes(valid_chest_zip):
    """Валидный грудной КТ-ZIP проходит улучшенную валидацию."""
    result = validation.validate_chest_ct_study(valid_chest_zip)
    assert result["valid"] is True
    assert result["orientation"] == "axial"
    assert result["modality"] == "CT"
    assert result["is_chest"] is True
    assert result["slices_count"] >= 10


def test_validate_chest_ct_study_rejects_cr(cr_study_dir):
    """Рентген (CR) отклоняется по модальности."""
    result = validation.validate_chest_ct_study(cr_study_dir)
    assert result["valid"] is False
    assert "not_ct_modality" in result["reason"]


def test_validate_chest_ct_study_rejects_non_dicom():
    """ZIP без DICOM отклоняется."""
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as f:
        path = f.name
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr("readme.txt", "hello")
    try:
        result = validation.validate_chest_ct_study(path)
        assert result["valid"] is False
        assert result["reason"] == "no_dicom_files"
    finally:
        os.unlink(path)


def test_validate_chest_ct_study_with_body_part_chest(valid_chest_zip):
    """BodyPartExamined chest позволяет пройти валидацию."""
    result = validation.validate_chest_ct_study(
        valid_chest_zip, require_body_part_chest=True
    )
    assert result["valid"] is True
    assert result["body_part"] == "CHEST"


def test_classify_study_orientation_main_series(valid_chest_zip):
    """Ориентация определяется по основной серии, scout игнорируется."""
    info = validation.classify_study_orientation(valid_chest_zip)
    assert info["orientation"] == "axial"
    assert info["agreement"] >= 0.8


def test_validate_series_geometry_monotonic(valid_chest_zip):
    """Геометрия основной серии согласована и позиции монотонны."""
    entries = validation._extract_dicom_entries(valid_chest_zip)
    groups = validation._group_by_series(entries)
    main_series = max(groups.values(), key=lambda s: len(s))
    geom = validation._validate_series_geometry(main_series)
    assert geom["valid"] is True
    assert geom["position_monotonic_axis"] is not None
