"""
Обучение lightweight классификатора корректности проекции КТ грудной клетки.

Использует синтетический датасет test/projection_labels.json.
Сохраняет модель, вектор признаков и отчёт об обучении.
"""

import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)


def flatten_record(record: Dict[str, Any]) -> Dict[str, Any]:
    """Преобразует вложенную структуру в плоский словарь признаков."""
    fs = record.get("best_series", {})
    flat = {
        # уровень исследования
        "total_series_count": record.get("total_series_count", 0),
        "valid_axial_series_count": record.get("valid_axial_series_count", 0),
        "total_slices": record.get("total_slices", 0),
        # уровень лучшей серии
        "slices_count": fs.get("slices_count", 0),
        "orientation_confidence": fs.get("orientation_confidence", 0.0),
        "orientation_agreement": fs.get("orientation_agreement", 0.0),
        "unique_orientations": fs.get("unique_orientations", 0),
        "has_oblique": int(fs.get("has_oblique", False)),
        "has_unknown_orientation": int(fs.get("has_unknown_orientation", False)),
        "unique_rows_count": fs.get("unique_rows_count", 0),
        "unique_columns_count": fs.get("unique_columns_count", 0),
        "unique_pixel_spacings_count": fs.get("unique_pixel_spacings_count", 0),
        "positions_count": fs.get("positions_count", 0),
        "position_monotonic": int(fs.get("position_monotonic", False)),
        "is_ct": int(fs.get("is_ct", False)),
        "ct_slice_ratio": fs.get("ct_slice_ratio", 0.0),
        "body_part_chest": int(fs.get("is_chest_body_part", False)),
        "body_part_other": int(fs.get("has_body_part", False) and not fs.get("is_chest_body_part", False)),
        "body_part_missing": int(not fs.get("has_body_part", False)),
        "has_localizer_image_type": int(fs.get("has_localizer_image_type", False)),
        # категориальные (предобработаем отдельно)
        "dominant_orientation": fs.get("dominant_orientation", "unknown"),
        "patient_position": fs.get("patient_position", "unknown") or "unknown",
    }
    return flat


def build_feature_matrix(records: List[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray, List[str], Dict[str, Any]]:
    """Строит матрицу признаков X и вектор меток y."""
    flat_records = [flatten_record(r) for r in records]

    # Собираем все возможные категории
    orientations = sorted(set(r["dominant_orientation"] for r in flat_records))
    patient_positions = sorted(set(r["patient_position"] for r in flat_records))
    # Ограничиваем patient_position топ-10 + other
    pos_counts = {}
    for r in flat_records:
        pos_counts[r["patient_position"]] = pos_counts.get(r["patient_position"], 0) + 1
    top_positions = sorted(pos_counts, key=lambda x: pos_counts[x], reverse=True)[:10]

    numeric_cols = [
        "total_series_count",
        "valid_axial_series_count",
        "total_slices",
        "slices_count",
        "orientation_confidence",
        "orientation_agreement",
        "unique_orientations",
        "has_oblique",
        "has_unknown_orientation",
        "unique_rows_count",
        "unique_columns_count",
        "unique_pixel_spacings_count",
        "positions_count",
        "position_monotonic",
        "is_ct",
        "ct_slice_ratio",
        "body_part_chest",
        "body_part_other",
        "body_part_missing",
        "has_localizer_image_type",
    ]

    feature_cols = list(numeric_cols)
    for o in orientations:
        feature_cols.append(f"orientation_{o}")
    for p in top_positions:
        feature_cols.append(f"patient_position_{p}")

    X = []
    y = []
    for r, flat in zip(records, flat_records):
        row = []
        for c in numeric_cols:
            val = flat.get(c)
            if val is None:
                val = 0.0
            row.append(float(val))
        # one-hot orientation
        for o in orientations:
            row.append(1.0 if flat["dominant_orientation"] == o else 0.0)
        # one-hot patient_position
        for p in top_positions:
            row.append(1.0 if flat["patient_position"] == p else 0.0)
        X.append(row)
        y.append(int(r.get("label", 1)))

    metadata = {
        "numeric_cols": numeric_cols,
        "orientations": orientations,
        "top_positions": top_positions,
    }
    return np.array(X), np.array(y), feature_cols, metadata


def train_model(dataset_path: str, output_dir: str, model_type: str = "rf") -> Dict[str, Any]:
    with open(dataset_path, encoding="utf-8") as f:
        data = json.load(f)

    records = data["records"]
    X, y, feature_cols, metadata = build_feature_matrix(records)

    # Разделение
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, np.arange(len(y)), test_size=0.25, random_state=42, stratify=y
    )

    if model_type == "rf":
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )
    elif model_type == "gb":
        model = GradientBoostingClassifier(
            n_estimators=150,
            max_depth=4,
            random_state=42,
        )
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_test, y_prob), 4),
    }

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="f1", n_jobs=-1)
    metrics["cv_f1_mean"] = round(float(np.mean(cv_scores)), 4)
    metrics["cv_f1_std"] = round(float(np.std(cv_scores)), 4)

    # Feature importances
    importances = model.feature_importances_
    top_features = sorted(
        zip(feature_cols, importances.tolist()),
        key=lambda x: x[1],
        reverse=True,
    )[:20]

    report = {
        "model_type": model_type,
        "dataset": {
            "total": len(records),
            "positive": int(sum(y)),
            "negative": int(len(y) - sum(y)),
            "train_size": len(y_train),
            "test_size": len(y_test),
        },
        "metrics": metrics,
        "classification_report": classification_report(y_test, y_pred, target_names=["incorrect", "correct"], output_dict=True),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "top_features": [{"feature": f, "importance": round(i, 6)} for f, i in top_features],
    }

    # Сохранение модели и метаданных
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    model_path = out / "projection_classifier.joblib"
    metadata_path = out / "projection_classifier_metadata.pkl"
    report_path = out / "projection_classifier_report.json"

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(metadata_path, "wb") as f:
        pickle.dump({"metadata": metadata, "feature_cols": feature_cols}, f)
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"[SAVE] Модель: {model_path}")
    print(f"[SAVE] Метаданные: {metadata_path}")
    print(f"[SAVE] Отчёт: {report_path}")
    print("Метрики:", json.dumps(metrics, ensure_ascii=False, indent=2))

    return report


def main():
    parser = argparse.ArgumentParser(description="Обучение классификатора проекций")
    parser.add_argument("--dataset", default="test/projection_labels.json")
    parser.add_argument("--output-dir", default="lungscan_tester/models")
    parser.add_argument("--model-type", default="rf", choices=["rf", "gb"])
    args = parser.parse_args()
    train_model(args.dataset, args.output_dir, args.model_type)


if __name__ == "__main__":
    main()
