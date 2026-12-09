# Модуль 3 — Прогнозирование оттока клиентов: ансамбли, Optuna и SHAP

- **Студент:** Архипов Кирилл Владимирович
- **Группа:** АСОиУбз-23-2
- **Преподаватель:** Спирин Игорь Сергеевич
- **Дата выполнения:** 2026-12-09
- **Репозиторий:** https://github.com/Nelond-prog/ml-course-Arkhipov

---

## О проекте

Решение задачи прогнозирования оттока абонентов телеком-оператора (**Telco Customer Churn**, 7 043 клиента) с применением современных ансамблевых алгоритмов и объяснимого ИИ: очистка скрытых строковых пропусков в `TotalCharges`, разведочный анализ (6 графиков EDA), конструирование 6 бизнес-признаков (включая `ChargeGrowthRatio` и `HasProtectionBundle`), сравнение четырёх ансамблей (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), байесовский тюнинг гиперпараметров **Optuna** (40 испытаний, прирост 5-Fold CV ROC-AUC на `+0.0168`), дополнительные эксперименты с **Soft Voting** и **Platt-калибровкой вероятностей**, полный **SHAP**-разбор (Summary, Bar, Waterfall и Dependence plots), сохранение артефактов и проверка удалённой загрузки с GitHub.

## Сравнительная таблица метрик (отложенная выборка 20%, `random_state=77`)

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC | Brier Score |
|--------|----------|-----------|--------|----------|---------|-------------|
| Random Forest (`balanced`) | 0.7594 | 0.5328 | 0.7594 | 0.6262 | 0.8412 | 0.1611 |
| XGBoost (`scale_pos_weight`) | 0.7693 | 0.5485 | 0.7406 | 0.6303 | 0.8418 | 0.1580 |
| LightGBM (базовый) | 0.7566 | 0.5295 | 0.7433 | 0.6185 | 0.8371 | 0.1614 |
| CatBoost (`Balanced`) | 0.7622 | 0.5369 | 0.7594 | 0.6290 | 0.8389 | 0.1612 |
| **LightGBM (Optuna, 40 trials — лучшая)** | 0.7395 | 0.5059 | **0.7968** | 0.6189 | **0.8451** | 0.1661 |
| **Soft Voting (4 ансамбля, бонус)** | 0.7608 | 0.5339 | 0.7781 | **0.6333** | 0.8441 | 0.1605 |
| **Calibrated LightGBM (Platt, бонус)** | **0.7963** | **0.6355** | 0.5455 | 0.5871 | 0.8445 | **0.1366** |

- **Лучший ROC-AUC и Recall (сохранена как `best_model.pkl`):** `LightGBM (Optuna)` — **ROC-AUC = 0.8451**, **Recall = 0.7968** (выявляет почти 80% клиентов, склонных к уходу; прирост CV ROC-AUC после Optuna: `0.8314 → 0.8482`).
- **Лучший F1-score:** `Soft Voting (4 ансамбля)` — **F1 = 0.6333**, **ROC-AUC = 0.8441**.
- **Лучшая калибровка вероятностей:** `Calibrated LightGBM (Platt)` снижает **Brier Score** с `0.1661` до **`0.1366`** при **Accuracy = 0.7963**.

## Удалённый инференс из репозитория

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-3-churn"

best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
label_encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## Состав папки модуля

- `notebook.ipynb` — полный отчёт из 14 разделов с графиками, Optuna, калибровкой и SHAP-анализом;
- `data/` — `telco_churn.csv`, `churn_info.md`;
- `models/` — `best_model.pkl`, `rf_model.pkl`, `xgb_model.pkl`, `lgbm_model.pkl`, `cat_model.pkl`, `voting_model.pkl`, `calibrated_model.pkl`, `scaler.pkl`, `label_encoders.pkl`, `feature_cols.json`, `metrics.json`;
- `examples/` — `eda_plots.png`, `roc_curves.png`, `feature_importance.png`, `shap_summary.png`, `shap_waterfall.png`;
- `requirements.txt` — зафиксированные версии библиотек.
