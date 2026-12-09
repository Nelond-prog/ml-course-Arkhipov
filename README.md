# 🎓 ML Course — Портфолио проектов

**Студент:** Архипов Кирилл Владимирович  
**Группа:** АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Учебный год:** 2026/2027  
**Репозиторий:** [https://github.com/Nelond-prog/ml-course-Arkhipov](https://github.com/Nelond-prog/ml-course-Arkhipov)

---

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) · [Ноутбук](./module-1-titanic/notebook.ipynb) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | ✅ Готово | [Открыть](./module-2-house-prices/) · [Ноутбук](./module-2-house-prices/notebook.ipynb) |
| 3 | `module-3-churn` | Ансамблевые методы (Optuna + SHAP) | ✅ Готово | [Открыть](./module-3-churn/) · [Ноутбук](./module-3-churn/notebook.ipynb) |

---

## 📊 Сводная таблица результатов

| Модуль | Датасет | Лучшая модель | Основная метрика | Доп. метрики / бонусы | Дата сдачи |
|--------|---------|---------------|------------------|-----------------------|------------|
| **1** | Titanic | Random Forest (`balanced`, бонус) / Decision Tree (`entropy`) | **ROC-AUC = 0.8628** (DT: **0.8474**) | Accuracy = 0.8268 (DT), F1 = 0.7626, Recall = 0.7681 · Бонус: SMOTE + LR, Gradient Boosting | 2026-12-09 |
| **2** | House Prices | Weighted Voting Blend (`Ridge+Lasso+ENet+LGBM`) / Lasso (`α=0.005`) | **R² (log) = 0.9256** (Lasso: **0.9243**) | R² ($) = 0.9399, RMSE = \$18 526, MAE = \$12 644 · Lasso отобрал 64 из 218 признаков | 2026-12-09 |
| **3** | Telco Customer Churn | LightGBM (`Optuna`, 40 trials) | **ROC-AUC = 0.8451** (CV: **0.8482**) | Recall = 0.7968, Soft Voting F1 = 0.6333 · Бонус: Platt Calibration (Brier = 0.1366, Acc = 0.7963) + SHAP | 2026-12-09 |

---

## 📁 Структура репозитория

```text
ml-course-Arkhipov/
├── README.md                      # Общее описание курса и сводка результатов
├── .gitignore                     # Исключения служебных файлов
├── module-1-titanic/              # Модуль 1: EDA и бинарная классификация
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, titanic_info.md
│   ├── models/                    # .pkl модели, scaler, le_sex, feature_cols.json, metrics.json
│   └── examples/                  # eda_plots.png, roc_curves.png, confusion_matrices.png
├── module-2-house-prices/         # Модуль 2: Предобработка и регрессия
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, house_prices_info.md
│   ├── models/                    # best_model, lr, ridge, lasso, enet, lgbm, scaler, json
│   └── examples/                  # eda_plots.png, predictions_scatter.png, residuals.png
└── module-3-churn/                # Модуль 3: Ансамблевые методы, Optuna и SHAP
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── data/                      # telco_churn.csv, churn_info.md
    ├── models/                    # best_model, rf, xgb, lgbm, cat, voting, calibrated, scaler, encoders, json
    └── examples/                  # eda_plots.png, roc_curves.png, feature_importance.png, shap_*.png
```
