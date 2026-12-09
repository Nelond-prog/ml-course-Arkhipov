# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Архипов Кирилл Владимирович, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/Nelond-prog/ml-course-Arkhipov](https://github.com/Nelond-prog/ml-course-Arkhipov)

---

## 🎯 Описание проекта

Реализация сквозного пайплайна бинарной классификации на наборе данных **Titanic — Machine Learning from Disaster**: первичный аудит и визуализация данных (EDA), групповая импутация пропусков, конструирование семейных и возрастных признаков, кодирование, стандартизация, сравнение линейного классификатора и энтропийного дерева решений с дополнительными методами (**SMOTE + Logistic Regression**, **Gradient Boosting**, **Random Forest**), интерпретация факторов выживания, функция `predict_passenger()` и проверка удалённой загрузки артефактов из репозитория.

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|--------|----------|-----------|--------|----------|---------|
| Logistic Regression (`C=0.8`, L2) | 0.8101 | 0.7692 | 0.7246 | 0.7463 | 0.8412 |
| **Decision Tree (`entropy`, `max_depth=4`)** | **0.8268** | **0.8167** | 0.7101 | 0.7597 | 0.8474 |
| SMOTE + Logistic Regression *(бонус)* | 0.7989 | 0.7324 | 0.7536 | 0.7429 | 0.8419 |
| Gradient Boosting *(бонус)* | 0.8212 | 0.7846 | 0.7391 | 0.7612 | 0.8445 |
| **Random Forest (`balanced`, бонус)** | 0.8156 | 0.7571 | **0.7681** | **0.7626** | **0.8628** |

- **Лучшая модель по ROC-AUC, F1 и Recall:** `Random Forest (balanced)` (**ROC-AUC = 0.8628**, **F1 = 0.7626**, **Recall = 0.7681**).
- **Лучшая из обязательных моделей (Accuracy и Precision):** `Decision Tree (entropy, max_depth=4)` (**Accuracy = 0.8268**, **Precision = 0.8167**, **ROC-AUC = 0.8474**).
- **Время обучения:** Decision Tree ~0.002 сек, Logistic Regression ~0.004 сек, SMOTE + LR ~0.009 сек, Gradient Boosting ~0.13 сек, Random Forest ~0.20 сек.

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/Nelond-prog/ml-course-Arkhipov/main/module-1-titanic"

# Загрузка обученной модели, scaler, кодировщика пола и списка признаков
lr_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-1-titanic/
├── README.md                  # Описание и результаты Модуля 1
├── notebook.ipynb             # Полный отчёт (14 разделов)
├── requirements.txt           # Зависимости модуля
├── data/
│   ├── train.csv              # Обучающая выборка (891 строка)
│   ├── test.csv               # Тестовая выборка (418 строк)
│   └── titanic_info.md        # Подробное описание датасета
├── models/
│   ├── lr_model.pkl           # Logistic Regression (C=0.8)
│   ├── dt_model.pkl           # Decision Tree (entropy, max_depth=4)
│   ├── lr_smote_model.pkl     # SMOTE + Logistic Regression (бонус)
│   ├── gb_model.pkl           # Gradient Boosting (бонус)
│   ├── rf_model.pkl           # Random Forest balanced (бонус)
│   ├── scaler.pkl             # StandardScaler
│   ├── le_sex.pkl             # LabelEncoder для Sex
│   ├── feature_cols.json      # Список признаков в строгом порядке
│   └── metrics.json           # Метрики всех моделей
└── examples/
    ├── eda_plots.png          # Сетка 2x3 графиков EDA
    ├── confusion_matrices.png # Матрицы ошибок моделей
    └── roc_curves.png         # Сравнение ROC-кривых
```
