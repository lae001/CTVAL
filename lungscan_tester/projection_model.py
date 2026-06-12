"""
ML-модель для оценки корректности проекции КТ грудной клетки.

Использует обученный RandomForest классификатор на DICOM-метаданных.
Предсказывает, является ли исследование корректно ориентированным
(аксиальная КТ грудной клетки без scout/localizer и геометрических нарушений).
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "projection_classifier.joblib"
METADATA_PATH = MODEL_DIR / "projection_classifier_metadata.pkl"

_validator_instance: Optional["ProjectionValidator"] = None


class ProjectionValidator:
    """Загружает обученную модель и предсказывает корректность проекции."""

    def __init__(self, model_path: Optional[str] = None, metadata_path: Optional[str] = None):
        self.model_path = Path(model_path) if model_path else MODEL_PATH
        self.metadata_path = Path(metadata_path) if metadata_path else METADATA_PATH
        self.model = None
        self.metadata = None
        self.feature_cols = None
        self._load()

    def _load(self) -> None:
        if not self.model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {self.model_path}")
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"Метаданные не найдены: {self.metadata_path}")

        with open(self.model_path, "rb") as f:
            self.model = pickle.load(f)
        with open(self.metadata_path, "rb") as f:
            loaded = pickle.load(f)
            self.metadata = loaded["metadata"]
            self.feature_cols = loaded["feature_cols"]

    def _flatten(self, validation_result: Dict[str, Any]) -> Dict[str, Any]:
        """Преобразует результат validate_chest_ct_study в плоский словарь."""
        fs = validation_result.get("details", {}).get("series_results", [])
        # Выбираем лучшую серию (valid с макс. срезами, иначе любую с макс. срезами)
        valid_series = [s for s in fs if s.get("valid")]
        if valid_series:
            best = max(valid_series, key=lambda s: s.get("slices_count", 0))
        elif fs:
            best = max(fs, key=lambda s: s.get("slices_count", 0))
        else:
            best = {}

        orient_info = best.get("details", {}).get("orientation", {})
        geom_info = best.get("details", {}).get("geometry", {})

        return {
            "total_series_count": len(fs),
            "valid_axial_series_count": sum(
                1 for s in fs
                if s.get("orientation") == "axial" and s.get("valid")
            ),
            "total_slices": sum(s.get("slices_count", 0) for s in fs),
            "slices_count": best.get("slices_count", 0),
            "orientation_confidence": orient_info.get("confidence", 0.0),
            "orientation_agreement": orient_info.get("agreement", 0.0),
            "unique_orientations": len(orient_info.get("orientations_distribution", {})),
            "has_oblique": int("oblique" in orient_info.get("orientations_distribution", {})),
            "has_unknown_orientation": int("unknown" in orient_info.get("orientations_distribution", {})),
            "unique_rows_count": len(geom_info.get("rows", [])),
            "unique_columns_count": len(geom_info.get("columns", [])),
            "unique_pixel_spacings_count": len(geom_info.get("pixel_spacings", [])),
            "positions_count": geom_info.get("positions_count", 0),
            "position_monotonic": int(geom_info.get("position_monotonic_axis") is not None),
            "is_ct": int("CT" in str(best.get("modality", "")).upper()),
            "ct_slice_ratio": 1.0 if best.get("modality", "").upper() == "CT" else 0.0,
            "body_part_chest": int(best.get("is_chest") is True),
            "body_part_other": int(best.get("body_part") is not None and best.get("is_chest") is not True),
            "body_part_missing": int(best.get("body_part") is None),
            "has_localizer_image_type": int(best.get("details", {}).get("has_localizer_image_type", False)),
            "dominant_orientation": best.get("orientation", "unknown") or "unknown",
            "patient_position": best.get("details", {}).get("patient_position") or "unknown",
        }

    def _to_vector(self, flat: Dict[str, Any]) -> np.ndarray:
        numeric_cols = self.metadata["numeric_cols"]
        orientations = self.metadata["orientations"]
        top_positions = self.metadata["top_positions"]

        row = []
        for c in numeric_cols:
            val = flat.get(c)
            if val is None:
                val = 0.0
            row.append(float(val))

        for o in orientations:
            row.append(1.0 if flat["dominant_orientation"] == o else 0.0)

        for p in top_positions:
            row.append(1.0 if flat.get("patient_position") == p else 0.0)

        return np.array(row).reshape(1, -1)

    def predict(self, validation_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Возвращает предсказание корректности проекции.

        Returns:
            {
                "ml_valid": bool,
                "ml_probability": float,
                "ml_features": Dict[str, Any],
            }
        """
        flat = self._flatten(validation_result)
        X = self._to_vector(flat)
        prob = float(self.model.predict_proba(X)[0][1])
        pred = bool(self.model.predict(X)[0] == 1)
        return {
            "ml_valid": pred,
            "ml_probability": round(prob, 6),
            "ml_features": flat,
        }

    def is_available(self) -> bool:
        return self.model is not None


def get_validator() -> ProjectionValidator:
    """Возвращает singleton-экземпляр валидатора."""
    global _validator_instance
    if _validator_instance is None or not _validator_instance.is_available():
        _validator_instance = ProjectionValidator()
    return _validator_instance


def predict_projection_validity(validation_result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Удобная функция для вызова из validation.py."""
    try:
        validator = get_validator()
        return validator.predict(validation_result)
    except Exception as e:
        return {
            "ml_valid": True,
            "ml_probability": 1.0,
            "ml_error": str(e),
        }
