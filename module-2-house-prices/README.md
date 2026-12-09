# 🏠 Module 2 — House Prices: Предобработка данных и регрессия

**Автор:** Архипов Кирилл Владимирович, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/Nelond-prog/ml-course-Arkhipov](https://github.com/Nelond-prog/ml-course-Arkhipov)

---

## 🎯 Описание проекта

Полный регрессионный пайплайн на датасете **House Prices — Advanced Regression Techniques** (Ames Housing Dataset, 1 460 объектов, 79 исходных признаков): аудит и доменная импутация пропусков (MNAR / MAR / MCAR), исключение двух аномальных выбросов, логарифмическое преобразование цены (`np.log1p`), конструирование 14 производных признаков (включая `LivingAreaRatio`, `BathPerRoom`, `GarageScore`, `LogLotArea`), порядковое и One-Hot кодирование, 5-fold кросс-валидация с кривыми валидации (`OLS`, `Ridge`, `Lasso`, `ElasticNet`), бонусные модели (**`LightGBM Regressor`** и взвешенный ансамбль **`VotingRegressor`**), диагностика остатков, интерпретация весов и функция прогнозирования `predict_price()`.

## 📊 Результаты моделей (тестовая выборка, 20%)

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE ($) | MAE ($) | R² ($) |
|--------|------------|-----------|----------|----------|---------|--------|
| Linear Regression (OLS) | 0.1257 | 0.0873 | 0.9003 | \$22 086 | \$14 861 | 0.9145 |
| Ridge (`alpha=200.0`, GridSearchCV) | 0.1163 | 0.0829 | 0.9146 | \$20 577 | \$14 040 | 0.9258 |
| **Lasso (`alpha=0.005`, GridSearchCV)** | **0.1095** | **0.0780** | **0.9243** | **\$19 016** | **\$13 000** | **0.9366** |
| ElasticNet (`alpha=0.01`, `l1_ratio=0.4`) | 0.1098 | 0.0785 | 0.9239 | \$19 028 | \$13 116 | 0.9366 |
| LightGBM Regressor *(бонус)* | 0.1154 | 0.0794 | 0.9161 | \$19 412 | \$13 342 | 0.9340 |
| **Weighted Voting Blend (`Ridge+Lasso+ENet+LGBM`)** *(бонус)* | **0.1086** | **0.0762** | **0.9256** | **\$18 526** | **\$12 644** | **0.9399** |

- **Лучшая линейная модель:** `Lasso` (**R² (log) = 0.9243**, **R² ($) = 0.9366**, **RMSE = \$19 016**), автоматически обнулила **154 из 218** малоинформативных признаков.
- **Лучшая модель в целом:** `Weighted Voting Blend` (**R² (log) = 0.9256**, **R² ($) = 0.9399**, **RMSE = \$18 526**, **MAE = \$12 644**).

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-2-house-prices"

# Загрузка лучшей линейной модели (Lasso), ансамбля (best_model), scaler и списка признаков
lasso_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-2-house-prices/
├── README.md                    # Описание и результаты Модуля 2
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── train.csv                # Обучающая выборка (1460 × 81)
│   ├── test.csv                 # Тестовая выборка (1459 × 80)
│   └── house_prices_info.md     # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (Weighted Voting Blend)
│   ├── lr_model.pkl             # Linear Regression (OLS)
│   ├── ridge_model.pkl          # Ridge (GridSearchCV)
│   ├── lasso_model.pkl          # Lasso (GridSearchCV)
│   ├── enet_model.pkl           # ElasticNet (GridSearchCV)
│   ├── lgbm_model.pkl           # LightGBM Regressor (бонус)
│   ├── scaler.pkl               # StandardScaler
│   ├── feature_cols.json        # 218 признаков в строгом порядке
│   └── metrics.json             # Метрики всех моделей
└── examples/
    ├── eda_plots.png            # Сетка 3x2 графиков EDA
    ├── predictions_scatter.png  # Реальные vs Предсказанные цены
    └── residuals.png            # Диагностика остатков и QQ-plot
```
