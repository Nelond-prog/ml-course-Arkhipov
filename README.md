# Курс «Машинное обучение и искусственный интеллект» — Практические работы

> **Студент:** Архипов Кирилл Владимирович  
> **Группа:** АСОиУбз-23-2  
> **Преподаватель:** Спирин Игорь Сергеевич  
> **Учебный год:** 2026/2027  
> **Репозиторий:** https://github.com/Nelond-prog/ml-course-Arkhipov

---

## Содержание и сводка результатов

В репозитории собраны **три завершённых практических модуля**, охватывающих базовую классификацию и EDA, регрессионный анализ с регуляризацией, а также современные ансамблевые методы, байесовский тюнинг гиперпараметров и интерпретацию моделей.

| № | Каталог модуля | Тема и задача | Статус | Лучшая модель и ключевые метрики |
|:-:|----------------|---------------|:------:|----------------------------------|
| 1 | [`module-1-titanic`](module-1-titanic/) | Разведочный анализ данных и бинарная классификация (*Titanic*) | ✅ Завершён | `Random Forest (balanced)`: **ROC-AUC = 0.8628**, F1 = 0.7626, Recall = 0.7681; `Decision Tree (entropy)`: **Acc = 0.8268**, ROC-AUC = 0.8474 |
| 2 | [`module-2-house-prices`](module-2-house-prices/) | Предобработка данных, инженерия признаков и регрессия (*Ames Housing*) | ✅ Завершён | `Weighted Voting Blend`: **RMSE (log) = 0.1086**, **R² (USD) = 0.9399**, RMSE = 18 526 USD, MAE = 12 644 USD (`Lasso`: RMSE_log = 0.1095) |
| 3 | [`module-3-churn`](module-3-churn/) | Ансамбли, оптимизация Optuna, калибровка и SHAP (*Telco Customer Churn*) | ✅ Завершён | `LightGBM (Optuna, 40 trials)`: **ROC-AUC = 0.8451**, **Recall = 0.7968** (`Soft Voting`: F1 = 0.6333; `Platt Calibrated`: Brier = 0.1366) |

---

## Архитектура репозитория

```text
ml-course-Arkhipov/
├── README.md
├── .gitignore
├── module-1-titanic/
│   ├── notebook.ipynb          # 14-раздельный отчёт с EDA, SMOTE, ансамблями и выводами
│   ├── README.md
│   ├── requirements.txt
│   ├── data/                   # train.csv, test.csv, titanic_info.md
│   ├── models/                 # *.pkl, scaler.pkl, le_sex.pkl, feature_cols.json, metrics.json
│   └── examples/               # eda_plots.png, confusion_matrices.png, roc_curves.png
├── module-2-house-prices/
│   ├── notebook.ipynb          # 14-раздельный отчёт с кривыми валидации, блендингом и диагностикой
│   ├── README.md
│   ├── requirements.txt
│   ├── data/                   # train.csv, test.csv, house_prices_info.md
│   ├── models/                 # best_model.pkl, ridge/lasso/enet/lgbm/lr, scaler.pkl, json
│   └── examples/               # eda_plots.png, predictions_scatter.png, residuals.png
└── module-3-churn/
    ├── notebook.ipynb          # 14-раздельный отчёт с Optuna, Soft Voting, Platt и SHAP
    ├── README.md
    ├── requirements.txt
    ├── data/                   # telco_churn.csv, churn_info.md
    ├── models/                 # best_model.pkl, rf/xgb/lgbm/cat/voting/calibrated, encoders, json
    └── examples/               # eda_plots.png, roc_curves.png, feature_importance.png, shap_*.png
```

---

## Быстрый старт и воспроизводимость

### 1. Локальный запуск ноутбуков

```bash
git clone https://github.com/Nelond-prog/ml-course-Arkhipov.git
cd ml-course-Arkhipov

# Пример установки зависимостей и запуска выбранного модуля:
cd module-3-churn
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```

### 2. Быстрая загрузка сохранённых моделей из GitHub

```python
import joblib
import requests
from io import BytesIO

# Пример загрузки оптимизированной модели оттока (Модуль 3)
BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-3-churn"
model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
features = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
print("Загружено признаков:", len(features))
```

---

## Используемый стек технологий

- **Анализ и табличная обработка:** `Python 3.12`, `NumPy`, `Pandas`, `SciPy`
- **Визуализация:** `Matplotlib`, `Seaborn`
- **Классическое ML и дисбаланс:** `Scikit-learn`, `imbalanced-learn (SMOTE)`
- **Градиентный бустинг:** `XGBoost`, `LightGBM`, `CatBoost`
- **Оптимизация и интерпретация:** `Optuna (TPE)`, `SHAP (TreeExplainer)`
- **Сериализация и удалённая загрузка:** `Joblib`, `Requests`
