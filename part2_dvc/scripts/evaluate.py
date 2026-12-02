import pandas as pd
import numpy as np
import yaml
import json

from pathlib import Path
from catboost import CatBoostRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score
)


# ===== Функция расчёта метрик =====
def calculate_metrics(y_true, y_pred):
    return {
        'MAE': float(
            mean_absolute_error(y_true, y_pred)
        ),
        'RMSE': float(
            np.sqrt(mean_squared_error(y_true, y_pred))
        ),
        'MAPE': float(
            mean_absolute_percentage_error(y_true, y_pred) * 100
        ),
        'R2': float(
            r2_score(y_true, y_pred)
        )
    }


def evaluate_model():
    # ===== Пути к файлам =====
    base_dir = Path(__file__).resolve().parents[1]

    data_dir = base_dir / 'data'
    models_dir = base_dir / 'models'

    # ===== Загрузка параметров =====
    with open(base_dir / 'params.yaml', 'r') as file:
        params = yaml.safe_load(file)

    preprocessing_params = params['preprocessing']

    target = preprocessing_params['target']
    cat_features = preprocessing_params['categorical_features']

    # ===== Загрузка тестовых данных =====
    test = pd.read_csv(data_dir / 'test_processed.csv')

    X_test = test.drop(columns=[target])
    y_test = test[target]

    for col in cat_features:
        X_test[col] = X_test[col].astype(str)

    # ===== Загрузка модели =====
    model = CatBoostRegressor()

    model.load_model(
        str(models_dir / 'catboost_model.cbm')
    )

    # ===== Получение предсказаний =====
    y_pred = model.predict(X_test)

    # ===== Расчёт метрик =====
    metrics = calculate_metrics(y_test, y_pred)

    # ===== Сохранение метрик =====
    with open(base_dir / 'metrics.json', 'w') as file:
        json.dump(metrics, file, indent=4)

    # ===== Вывод результатов =====
    for name, value in metrics.items():
        print(f'{name}: {value:.4f}')


if __name__ == '__main__':
    evaluate_model()