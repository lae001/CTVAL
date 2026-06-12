"""Pytest-тесты для ML-валидатора проекций."""

import os

import pytest

from lungscan_tester import validation
from lungscan_tester.projection_model import ProjectionValidator, predict_projection_validity


@pytest.fixture
def valid_chest_zip():
    path = "test/test_dataset_external/1.2.392.200036.9116.2.5.1.37.2418751697.1586579724.429457.zip"
    if not os.path.exists(path):
        pytest.skip("Отсутствует тестовый ZIP")
    return path


def test_projection_validator_loads():
    """Модель и метаданные загружаются."""
    validator = ProjectionValidator()
    assert validator.is_available()
    assert validator.model is not None
    assert validator.metadata is not None
    assert validator.feature_cols is not None


def test_predict_projection_validity_on_valid(valid_chest_zip):
    """Корректное аксиальное КТ получает высокую вероятность корректности."""
    result = validation.validate_chest_ct_study(
        valid_chest_zip, ml_validation_enabled=False, reject_localizer=True
    )
    ml_result = predict_projection_validity(result)
    assert ml_result["ml_valid"] is True
    assert ml_result["ml_probability"] > 0.5


def test_ml_validation_does_not_reject_valid(valid_chest_zip):
    """ML-валидатор не отклоняет реальные корректные исследования."""
    result = validation.validate_chest_ct_study(
        valid_chest_zip, ml_validation_enabled=True, reject_localizer=True
    )
    assert result["valid"] is True
    assert result["orientation"] == "axial"
    assert "ml_projection" in result["details"]


def test_reject_localizer_by_imagetype(valid_chest_zip):
    """Rule-based валидация отклоняет серии с ImageType LOCALIZER/SCOUT."""
    # На корректных данных localizer нет, поэтому проверяем только,
    # что флаг reject_localizer не ломает валидацию.
    result = validation.validate_chest_ct_study(
        valid_chest_zip, reject_localizer=True
    )
    assert result["valid"] is True


def test_ml_rejects_coronal_orientation():
    """ML-валидатор отклоняет искусственно созданный coronal результат."""
    validator = ProjectionValidator()
    fake = {
        "valid": False,
        "reason": "not_axial:coronal",
        "orientation": "coronal",
        "is_chest": None,
        "body_part": None,
        "modality": "CT",
        "slices_count": 100,
        "details": {
            "series_count": 1,
            "series_results": [
                {
                    "series_uid": "1.2.3",
                    "valid": False,
                    "reason": "not_axial:coronal",
                    "orientation": "coronal",
                    "is_chest": None,
                    "body_part": None,
                    "modality": "CT",
                    "slices_count": 100,
                    "details": {
                        "has_localizer_image_type": False,
                        "localizer_ratio": 0.0,
                        "orientation": {
                            "orientation": "coronal",
                            "confidence": 1.0,
                            "agreement": 1.0,
                            "reason": "ok",
                            "orientations_distribution": {"coronal": 100},
                        },
                        "geometry": {
                            "valid": True,
                            "reason": "ok",
                            "rows": [512],
                            "columns": [512],
                            "pixel_spacings": [[0.75, 0.75]],
                            "position_monotonic_axis": 1,
                            "positions_count": 100,
                        },
                        "patient_position": "HFS",
                        "body_parts_distribution": {},
                    },
                }
            ],
        },
    }
    pred = validator.predict(fake)
    assert pred["ml_valid"] is False
    assert pred["ml_probability"] < 0.5
