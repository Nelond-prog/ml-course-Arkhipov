# 📉 Module 3 — Customer Churn: Ансамблевые методы

**Автор:** Архипов Кирилл Владимирович, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/Nelond-prog/ml-course-Arkhipov](https://github.com/Nelond-prog/ml-course-Arkhipov)

---

## 🎯 Описание проекта

Сквозная система прогнозирования оттока абонентов на датасете **Telco Customer Churn** (7 043 клиента, 19 исходных признаков → 25 после Feature Engineering): очистка скрытых строковых пропусков в `TotalCharges`, разведочный анализ (6 графиков EDA), конструирование 6 бизнес-признаков (`TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`, `ChargeGrowthRatio`, `HasProtectionBundle`), сравнение 4 ансамблевых алгоритмов (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), байесовский подбор гиперпараметров **Optuna** (40 trials, 5-fold `StratifiedKFold`), дополнительные эксперименты с **Soft Voting** и **Platt-калибровкой вероятностей**, а также глобальная и локальная интерпретация решений через **SHAP**.

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC | Время обучения |
|--------|----------|-----------|--------|----------|---------|----------------|
| Random Forest (`balanced`) | 0.7594 | 0.5328 | 0.7594 | 0.6262 | 0.8412 | ~0.33 сек |
| XGBoost (`scale_pos_weight`) | 0.7693 | 0.5485 | 0.7406 | 0.6303 | 0.8418 | ~0.24 сек |
| LightGBM (базовый) | 0.7566 | 0.5295 | 0.7433 | 0.6185 | 0.8371 | **~0.20 сек** |
| CatBoost (`Balanced`) | 0.7622 | 0.5369 | 0.7594 | 0.6290 | 0.8389 | ~0.94 сек |
| **LightGBM (Optuna, 40 trials)** | 0.7395 | 0.5059 | **0.7968** | 0.6189 | **0.8451** | ~0.31 сек |
| **Soft Voting (4 ансамбля, бонус)** | 0.7608 | 0.5339 | 0.7781 | **0.6333** | 0.8441 | ~1.32 сек |
| **Calibrated LightGBM (Platt, бонус)** | **0.7963** | **0.6355** | 0.5455 | 0.5871 | 0.8445 | ~0.94 сек |

- **Лучшая модель по ROC-AUC и Recall:** `LightGBM (Optuna)` — **ROC-AUC = 0.8451** (прирост **+1.68 п.п.** на 5-fold CV: `0.8314 → 0.8482`), **Recall = 0.7968** (выявляет почти 80% уходящих абонентов).
- **Лучшая модель по F1-score:** бонусный `Soft Voting (4 ансамбля)` (**F1 = 0.6333**, **ROC-AUC = 0.8441**).
- **Лучшая калибровка вероятностей и Accuracy:** `Calibrated LightGBM (Platt)` (**Accuracy = 0.7963**, **Precision = 0.6355**, **Brier Score = 0.1366** против `0.1661` до калибровки).

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-3-churn"

# Загрузка лучшей модели (LightGBM Optuna), кодировщиков и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
label_encoders = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/label_encoders.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-3-churn/
├── README.md                    # Описание и результаты Модуля 3
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── telco_churn.csv          # Датасет Telco Customer Churn (7043 × 21)
│   └── churn_info.md            # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (LightGBM Optuna)
│   ├── rf_model.pkl             # Random Forest
│   ├── xgb_model.pkl            # XGBoost
│   ├── lgbm_model.pkl           # LightGBM (базовый)
│   ├── cat_model.pkl            # CatBoost
│   ├── voting_model.pkl         # Soft Voting (4 ансамбля, бонус)
│   ├── calibrated_model.pkl     # Calibrated LightGBM (Platt, бонус)
│   ├── scaler.pkl               # StandardScaler
│   ├── label_encoders.pkl       # Словарь LabelEncoder для категориальных признаков
│   ├── feature_cols.json        # 25 признаков в строгом порядке
│   └── metrics.json             # Метрики всех моделей и параметры Optuna
└── examples/
    ├── eda_plots.png            # Сетка 3x2 графиков EDA
    ├── roc_curves.png           # Сравнение ROC-кривых ансамблей
    ├── feature_importance.png   # Важность признаков в 4 ансамблях
    ├── shap_summary.png         # Глобальный SHAP Summary plot
    └── shap_waterfall.png       # Локальный SHAP Waterfall plot для клиента 7216-EWTRS
```
