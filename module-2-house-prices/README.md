# Модуль 2 — Прогнозирование цен на недвижимость (House Prices)

- **Студент:** Архипов Кирилл Владимирович
- **Группа:** АСОиУбз-23-2
- **Преподаватель:** Спирин Игорь Сергеевич
- **Дата выполнения:** 2026-12-09
- **Репозиторий:** https://github.com/Nelond-prog/ml-course-Arkhipov

---

## О проекте

Полный регрессионный пайплайн для прогнозирования стоимости жилых домов по датасету **Ames Housing (House Prices: Advanced Regression Techniques)**: аудит и доменная импутация пропусков, очистка от двух аномальных выбросов, логарифмирование целевой переменной (`np.log1p`), конструирование 14 новых признаков (включая `LivingAreaRatio`, `BathPerRoom`, `GarageScore`, `LogLotArea`), сравнение OLS, регуляризованных линейных моделей (`Ridge`, `Lasso`, `ElasticNet` с подбором по 5-fold кросс-валидации), градиентного бустинга **`LightGBM`** и взвешенного ансамбля **`VotingRegressor`**, диагностика остатков, интерпретация весов, функция `predict_price()` и проверка удалённой загрузки артефактов из GitHub.

## Сравнительная таблица метрик (отложенная выборка 20%, `random_state=123`)

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE (USD) | MAE (USD) | R² (USD) |
|--------|------------|-----------|----------|------------|-----------|----------|
| Linear Regression (OLS) | 0.1257 | 0.0873 | 0.9003 | 22 086 | 14 861 | 0.9145 |
| Ridge (`alpha=200.0`) | 0.1163 | 0.0829 | 0.9146 | 20 577 | 14 040 | 0.9258 |
| **Lasso (`alpha=0.005`)** | 0.1095 | 0.0780 | 0.9243 | 19 016 | 13 000 | 0.9366 |
| ElasticNet (`alpha=0.01`, `l1_ratio=0.4`) | 0.1098 | 0.0785 | 0.9239 | 19 028 | 13 116 | 0.9366 |
| LightGBM Regressor *(бонус)* | 0.1154 | 0.0794 | 0.9161 | 19 412 | 13 342 | 0.9340 |
| **Weighted Voting Blend *(бонус, лучшая)*** | **0.1086** | **0.0762** | **0.9256** | **18 526** | **12 644** | **0.9399** |

- **Лучшая модель (сохранена как `best_model.pkl`):** взвешенный ансамбль `VotingRegressor` (`Ridge` + `Lasso` + `ElasticNet` + `LightGBM`) — **RMSE (log) = 0.1086**, **R² (USD) = 0.9399**, **RMSE = 18 526 USD**, **MAE = 12 644 USD**.
- **Лучшая линейная модель:** `Lasso (alpha=0.005)` — **RMSE (log) = 0.1095**, **R² (USD) = 0.9366**; при этом L1-регуляризация автоматически обнулила **154 из 218 признаков**, оставив 64 наиболее информативных фактора.

## Удалённый инференс из репозитория

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-2-house-prices"

best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## Состав папки модуля

- `notebook.ipynb` — полный отчёт из 14 разделов с графиками, диагностикой остатков и выводами;
- `data/` — `train.csv`, `test.csv`, `house_prices_info.md`;
- `models/` — `best_model.pkl`, `lr_model.pkl`, `ridge_model.pkl`, `lasso_model.pkl`, `enet_model.pkl`, `lgbm_model.pkl`, `scaler.pkl`, `feature_cols.json`, `metrics.json`;
- `examples/` — `eda_plots.png`, `predictions_scatter.png`, `residuals.png`;
- `requirements.txt` — зафиксированные версии библиотек.
