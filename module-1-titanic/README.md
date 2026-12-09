# Модуль 1 — Разведочный анализ и классификация (Titanic)

- **Студент:** Архипов Кирилл Владимирович
- **Группа:** АСОиУбз-23-2
- **Преподаватель:** Спирин Игорь Сергеевич
- **Дата выполнения:** 2026-12-09
- **Репозиторий:** https://github.com/Nelond-prog/ml-course-Arkhipov

---

## О проекте

Реализация сквозного пайплайна бинарной классификации на наборе данных **Titanic — Machine Learning from Disaster**: первичный аудит и визуализация данных (EDA), групповая импутация пропусков, конструирование семейных и возрастных признаков, кодирование, стандартизация, сравнение линейного классификатора и энтропийного дерева решений с тремя дополнительными моделями (**SMOTE + Logistic Regression**, **Gradient Boosting**, **Random Forest**), интерпретация факторов выживания, функция `predict_passenger()` и проверка удалённой загрузки артефактов из GitHub.

## Сравнительная таблица метрик (отложенная выборка 20%, `random_state=2026`)

| Алгоритм | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|----------|----------|-----------|--------|----------|---------|
| Logistic Regression (`C=0.8`, L2) | 0.8101 | 0.7692 | 0.7246 | 0.7463 | 0.8412 |
| **Decision Tree (`entropy`, `max_depth=4`)** | **0.8268** | **0.8167** | 0.7101 | 0.7597 | 0.8474 |
| SMOTE + Logistic Regression *(бонус)* | 0.7989 | 0.7324 | 0.7536 | 0.7429 | 0.8419 |
| Gradient Boosting *(бонус)* | 0.8212 | 0.7846 | 0.7391 | 0.7612 | 0.8445 |
| **Random Forest (`balanced`, бонус)** | 0.8156 | 0.7571 | **0.7681** | **0.7626** | **0.8628** |

- **Лучший ROC-AUC и F1-score:** `Random Forest (balanced)` — **ROC-AUC = 0.8628**, **F1 = 0.7626**, **Recall = 0.7681**.
- **Лучшая из обязательных моделей:** `Decision Tree (entropy, max_depth=4)` — **Accuracy = 0.8268**, **ROC-AUC = 0.8474**.

## Удалённый инференс из репозитория

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-1-titanic"

lr_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## Состав папки модуля

- `notebook.ipynb` — полный отчёт из 14 разделов с графиками и выводами;
- `data/` — `train.csv`, `test.csv`, `titanic_info.md`;
- `models/` — `lr_model.pkl`, `dt_model.pkl`, `rf_model.pkl`, `gb_model.pkl`, `lr_smote_model.pkl`, `scaler.pkl`, `le_sex.pkl`, `feature_cols.json`, `metrics.json`;
- `examples/` — `eda_plots.png`, `confusion_matrices.png`, `roc_curves.png`;
- `requirements.txt` — зафиксированные версии библиотек.
