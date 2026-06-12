# Отчёт: валидация всех тестовых данных

Проверены данные из `test/`, включая:
- `Dataset_for_self-testing_of_AI_services_(AIE20_SELFTEST)` — 41 случай (CT, LDCT, FLG, MMG, XR);
- `archive (1)/dicoms` — рентгенография грудной клетки (chest x-ray);
- `archive/HippocampalMRISlices` — МРТ гиппокампа (MRI).

## 1. Общая сводка

- Всего проверено: **43**
- CT/LDCT (ожидается PASS): **12**
- Не-CT (ожидается FAIL): **31**
- Rule-based принял (valid): **12**
- Rule-based отклонил (invalid): **31**

## 2. Результаты по группам модальностей

| Группа | Количество | Принято | Отклонено | Примечание |
|--------|------------|---------|-----------|------------|
| CT | 7 | 7 | 0 | ожидалось PASS |
| LDCT | 5 | 5 | 0 | ожидалось PASS |
| FLG | 8 | 0 | 8 | ожидалось FAIL |
| MMG | 4 | 0 | 4 | ожидалось FAIL |
| XR | 17 | 0 | 17 | ожидалось FAIL |
| XR/CR | 1 | 0 | 1 | ожидалось FAIL |
| MR | 1 | 0 | 1 | ожидалось FAIL |

## 3. Детальные результаты по каждому случаю

| ID | Датасет | Модальность | Производитель | New valid | Ориентация | Срезов | Body part | Причина отказа | ML prob | ML переопределил |
|----|---------|-------------|---------------|-----------|------------|--------|-----------|----------------|---------|------------------|
| 1 | AIE20_SELFTEST | CT | Siemens / Somatom Emotion | ✅ PASS | axial | 274 | CHEST | ok | 0.518 | Нет |
| 2 | AIE20_SELFTEST | CT | Siemens / Somatom Sensati | ✅ PASS | axial | 401 | CHEST | ok | 0.723 | Нет |
| 3 | AIE20_SELFTEST | CT | Toshiba Medical Syst / Aquilion 64 | ✅ PASS | axial | 1201 | CHEST | ok | 0.788 | Нет |
| 4 | AIE20_SELFTEST | CT | Toshiba Medical Syst / Alexion TSX-032 | ✅ PASS | axial | 451 | CHEST | ok | 0.759 | Нет |
| 5 | AIE20_SELFTEST | CT | Toshiba Medical Syst / Aquilion 32 | ✅ PASS | axial | 416 | CHEST | ok | 0.732 | Нет |
| 6 | AIE20_SELFTEST | CT | GE Medical Systems,  / Optima CT 660 | ✅ PASS | axial | 585 | - | ok | 0.869 | Нет |
| 7 | AIE20_SELFTEST | CT | GE Medical Systems,  / Light Speed VCT | ✅ PASS | axial | 241 | - | ok | 0.679 | Нет |
| 8 | AIE20_SELFTEST | FLG | Электрон / ФЦ-01 "Электрон | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.121 | Нет |
| 9 | AIE20_SELFTEST | FLG | ЗАО «РЕНТГЕНПРОМ» / Про граф РП 400 | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.121 | Нет |
| 10 | AIE20_SELFTEST | FLG | АМИКО / ПроСкан-2000 | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| 11 | AIE20_SELFTEST | FLG | ЗАО «РЕНТГЕНПРОМ» / ПроСкан-2000 | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| 12 | AIE20_SELFTEST | FLG | С.П. ГЕЛПИК / РенексФлюоро | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 13 | AIE20_SELFTEST | FLG | С.П. ГЕЛПИК / ФЦМ Барс-"Ренек | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 14 | AIE20_SELFTEST | FLG | С.П. ГЕЛПИК / ФМЦ | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 15 | AIE20_SELFTEST | FLG | С.П. ГЕЛПИК / Ренекс ФЛ | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 16 | AIE20_SELFTEST | LDCT | Toshiba Medical Syst / Aquilion 64 | ✅ PASS | axial | 701 | CHEST | ok | 0.807 | Нет |
| 17 | AIE20_SELFTEST | LDCT | Toshiba Medical Syst / Alexion TSX-032 | ✅ PASS | axial | 571 | CHEST | ok | 0.828 | Нет |
| 18 | AIE20_SELFTEST | LDCT | Toshiba Medical Syst / Aquilion 32 | ✅ PASS | axial | 901 | CHEST | ok | 0.810 | Нет |
| 19 | AIE20_SELFTEST | LDCT | GE Medical Systems,  / Optima CT 660 | ✅ PASS | axial | 266 | - | ok | 0.680 | Нет |
| 20 | AIE20_SELFTEST | LDCT | GE Medical Systems,  / Light Speed VCT | ✅ PASS | axial | 217 | - | ok | 0.673 | Нет |
| 21 | AIE20_SELFTEST | MMG | Planmed / Clarity | ❌ FAIL | - | 4 | - | not_ct_modality:MG | 0.121 | Нет |
| 22 | AIE20_SELFTEST | MMG | Fujifilm / Amulet | ❌ FAIL | - | 1 | - | not_ct_modality:MG | 0.126 | Нет |
| 23 | AIE20_SELFTEST | MMG | ЗАО "Медицинские тех / Маммо-4МТ | ❌ FAIL | - | 1 | - | not_ct_modality:MG | 0.126 | Нет |
| 24 | AIE20_SELFTEST | MMG | ЗАО "Медицинские тех / Маммо-3МТ | ❌ FAIL | - | 1 | - | not_ct_modality:MG | 0.126 | Нет |
| 25 | AIE20_SELFTEST | XR | Toshiba Medical Syst / Zexira | ❌ FAIL | - | 3 | - | not_ct_modality:RF | 0.121 | Нет |
| 26 | AIE20_SELFTEST | XR | АМИКО / Медикс-РЦ-Амико | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 27 | AIE20_SELFTEST | XR | ЗАО "Медицинские тех / АПОЛЛО | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 28 | AIE20_SELFTEST | XR | С.П. ГЕЛПИК / РДК 50/6 | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 29 | AIE20_SELFTEST | XR | ITALRAY s.r.l. / Clinomat | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.121 | Нет |
| 30 | AIE20_SELFTEST | XR | GE Medical Systems,  / Definium 6000 | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.121 | Нет |
| 31 | AIE20_SELFTEST | XR | Fujifilm / FDR Acselerate | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| 32 | AIE20_SELFTEST | XR | С.П. ГЕЛПИК / КРД50/7 | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 33 | AIE20_SELFTEST | XR | ЗАО "Медицинские тех / Мобирен-МТ | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 34 | AIE20_SELFTEST | XR | Toshiba Medical Syst / Raffine DREX-RF | ❌ FAIL | - | 2 | - | not_ct_modality:RF | 0.121 | Нет |
| 35 | AIE20_SELFTEST | XR | Toshiba Medical Syst / Radrex | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| 36 | AIE20_SELFTEST | XR | КПО «Медаппаратура» / РДК-ВСМ | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.121 | Нет |
| 37 | AIE20_SELFTEST | XR | С.П. ГЕЛПИК / Ренкс-РЦ | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 38 | AIE20_SELFTEST | XR | Quantum Medical Imag / Q-Rad | ❌ FAIL | - | 2 | - | not_ct_modality:DX | 0.121 | Нет |
| 39 | AIE20_SELFTEST | XR | Рентинмед / РИМ | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| 40 | AIE20_SELFTEST | XR | ТМО НИИЭМ / СД-РА ТМО | ❌ FAIL | - | 1 | - | not_ct_modality:CR | 0.126 | Нет |
| 41 | AIE20_SELFTEST | XR | GE Medical Systems,  / Brivo DR-F | ❌ FAIL | - | 2 | - | not_ct_modality:DX | 0.121 | Нет |
| archive_1 | archive (1) | XR/CR | - | ❌ FAIL | - | 1 | - | not_ct_modality:DX | 0.126 | Нет |
| archive_mri | archive | MR | - | ❌ FAIL | - | 392 | - | not_ct_modality:MR | 0.168 | Нет |

## 4. Анализ CT/LDCT (грудная клетка)

Всего CT/LDCT: **12**, принято: **12**, отклонено: **0**.

Все CT/LDCT прошли валидацию.

## 5. Анализ не-CT данных (должны быть отклонены)

Всего не-CT: **31**, корректно отклонено: **31**, ошибочно принято: **0**.

✅ Все не-CT данные корректно отклонены.

Примеры корректно отклонённых не-CT:

- `8` (FLG): not_ct_modality:DX
- `9` (FLG): not_ct_modality:DX
- `10` (FLG): not_ct_modality:DX
- `11` (FLG): not_ct_modality:DX
- `12` (FLG): not_ct_modality:CR
- `13` (FLG): not_ct_modality:CR
- `14` (FLG): not_ct_modality:CR
- `15` (FLG): not_ct_modality:CR
- `21` (MMG): not_ct_modality:MG
- `22` (MMG): not_ct_modality:MG

## 6. Роль ML-валидатора

ML-валидатор не переопределял решение rule-based на этих данных.

## 7. Выводы

1. **CT/LDCT грудной клетки** корректно проходят валидацию.
2. **Не-CT модальности** (XR/CR, FLG, MMG, MRI) корректно отклоняются, в основном по причине `not_ct_modality`.
3. **ML-валидатор** на текущих данных не дал ложных отказов и не переопределял rule-based.
4. Валидация устойчива к разным производителям и моделям КТ-сканеров.
