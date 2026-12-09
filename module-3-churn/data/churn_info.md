# Справка по датасету Telco Customer Churn (Модуль 3)

**Источник:** Kaggle / IBM Sample Data — *Telco Customer Churn* (https://www.kaggle.com/datasets/blastchar/telco-customer-churn)  
**Предметная область:** Анализ удержания абонентов телекоммуникационного оператора (бинарная классификация оттока).

## Основные параметры выборки

- **Файл:** `telco_churn.csv` (**7 043 клиента × 21 столбец**).
- **Идентификатор:** `customerID` (исключается из признаков).
- **Признаки (19 исходных):**
  - *Демографические (4):* `gender`, `SeniorCitizen`, `Partner`, `Dependents`.
  - *Подключённые услуги (9):* `PhoneService`, `MultipleLines`, `InternetService`, `OnlineSecurity`, `OnlineBackup`, `DeviceProtection`, `TechSupport`, `StreamingTV`, `StreamingMovies`.
  - *Контракт и финансы (6):* `tenure`, `Contract`, `PaperlessBilling`, `PaymentMethod`, `MonthlyCharges`, `TotalCharges`.
- **Целевая переменная (`Churn`):**
  - `No` (`0`, остался): **5 174** абонентов (**73.46%**);
  - `Yes` (`1`, ушёл): **1 869** абонентов (**26.54%**).

## Особенности очистки и Feature Engineering

1. В столбце `TotalCharges` обнаружено **11 скрытых пропусков** (пробельные строки у новых клиентов с `tenure = 0`), из-за чего Pandas читает его как `object`. Столбец переводится в числовой формат через `pd.to_numeric(..., errors='coerce')` с заполнением пропусков медианой.
2. Помимо 4 базовых производных признаков (`TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`), в данном проекте добавлены индекс роста ежемесячного чека (`ChargeGrowthRatio`) и бинарный флаг комплексной защиты (`HasProtectionBundle`: одновременное наличие `OnlineSecurity` и `TechSupport`).
