# CTVAL — Chest CT projection validator

Проверяет, что DICOM-исследование является корректной **аксиальной КТ грудной клетки** (или LDCT), прежде чем подавать его на вход модели классификации патологий.

Что проверяется:
- модальность — только `CT` / `LDCT`;
- отбраковка серий `LOCALIZER` / `SCOUT` / `PROJECTION IMAGE` по `ImageType`;
- ориентация срезов по `ImageOrientationPatient` (должна быть `axial`);
- геометрическая согласованность серии (размеры, pixel spacing, IOP, монотонность позиций);
- минимальное число срезов;
- `BodyPartExamined` (опционально);
- лёгкий ML-валидатор проекции на основе DICOM-метаданных (опционально).

## Структура

```
.
├── lungscan_tester/
│   ├── __init__.py
│   ├── validation.py              # rule-based валидация
│   ├── projection_model.py        # ML-валидатор проекции
│   ├── models/
│   │   ├── projection_classifier.joblib
│   │   └── projection_classifier_metadata.pkl
│   └── tests/
│       ├── test_validation.py
│       └── test_projection_model.py
├── scripts/
│   ├── validate_all_test_data.py  # пример массовой валидации
│   ├── extract_dicom_features.py
│   ├── train_projection_classifier.py
│   ├── generate_synthetic_negatives.py
│   ├── test_ml_on_synthetic_negatives.py
│   ├── compare_validation.py
│   ├── compare_ml_validation.py
│   └── generate_projection_report.py
├── reports/
│   ├── REPORT_PROJECTION_VALIDATION.md
│   └── REPORT_ALL_TEST_DATA_VALIDATION.md
├── requirements.txt
└── README.md
```

## Установка

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Быстрый старт

```python
from lungscan_tester.validation import validate_chest_ct_study

result = validate_chest_ct_study(
    "path/to/study",          # папка с DICOM или .zip
    min_slices=10,
    require_body_part_chest=False,
    ml_validation_enabled=True,
)

print(result["valid"])      # True / False
print(result["reason"])     # "ok" или причина отказа
print(result["orientation"])
print(result["slices_count"])
print(result["body_part"])
```

Если `ml_validation_enabled=True`, результат будет дополнен:

```python
ml = result["details"]["ml_projection"]
print(ml["ml_valid"])         # True / False
print(ml["ml_probability"])   # вероятность корректной проекции
```

## CLI / массовая валидация

```bash
# валидация всех исследований в папке с реестром Excel
python scripts/validate_all_test_data.py

# извлечение DICOM-метаданных
python scripts/extract_dicom_features.py --input test/ --output features.json

# обучение классификатора проекции
python scripts/train_projection_classifier.py \
    --features features.json \
    --labels labels.json \
    --output-dir lungscan_tester/models
```

## Демонстрация на синтетических DICOM

Если под рукой нет реальных исследований, запустите демо-скрипт. Он создаёт папку `demo_data/` с восьмью synthetic-кейсами и прогоняет их через валидатор с включённым ML:

```bash
python demo.py
```

Пример вывода:

```text
[OK] valid_ct             expected=True  got=True  | reason=ok
[OK] coronal_ct           expected=False got=False | reason=not_axial:coronal
[OK] sagittal_ct          expected=False got=False | reason=not_axial:sagittal
[OK] oblique_ct           expected=False got=False | reason=not_axial:None
[OK] xray                 expected=False got=False | reason=not_ct_modality:DX
[OK] mri                  expected=False got=False | reason=not_ct_modality:MR
[OK] scout                expected=False got=False | reason=localizer_scout_series
[OK] few_slices           expected=False got=False | reason=too_few_slices:5<10

Корректно классифицировано: 8/8
```

## Тесты

```bash
pytest lungscan_tester/tests/ -q
```

> Тесты `test_validation.py`, которым нужны реальные DICOM-данные, будут пропущены (`skip`), если директории `test/` и `CT/` отсутствуют.

## Интерпретация результатов

Основные причины отказа (`result["reason"]`):

| Причина | Описание |
|---------|----------|
| `no_dicom_files` | Не найдено DICOM-файлов |
| `not_ct_modality:XX` | Модальность не `CT`/`LDCT` |
| `localizer_scout_series` | Серия является скаутом/локализатором |
| `not_axial:coronal/sagittal/oblique` | Срезы не аксиальные |
| `geometry_mismatch:...` | Несогласованность геометрии серии |
| `too_few_slices:N<10` | Мало срезов |
| `body_part_not_chest:...` | `BodyPartExamined` не грудная клетка (если включена проверка) |
| `ml_projection_invalid:...` | ML-валидатор отклонил проекцию |

## Лицензия

Для внутреннего использования.
