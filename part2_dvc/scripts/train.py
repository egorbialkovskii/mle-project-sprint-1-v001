import pandas as pd
import yaml

from pathlib import Path
from catboost import CatBoostRegressor


def train_model():
    # ===== Пути к файлам =====
    base_dir = Path(__file__).resolve().parents[1]

    data_dir = base_dir / 'data'
    models_dir = base_dir / 'models'

    models_dir.mkdir(parents=True, exist_ok=True)

    # ===== Загрузка параметров =====
    with open(base_dir / 'params.yaml', 'r') as file:
        params = yaml.safe_load(file)

    model_params = params['model']
    preprocessing_params = params['preprocessing']

    target = preprocessing_params['target']
    cat_features = preprocessing_params['categorical_features']

    # ===== Загрузка данных =====
    train = pd.read_csv(data_dir / 'train_processed.csv')

    X_train = train.drop(columns=[target])
    y_train = train[target]

    # ===== Восстановление категориальных типов =====
    for col in cat_features:
        X_train[col] = X_train[col].astype(str)

    # ===== Обучение модели =====
    model = CatBoostRegressor(
        **model_params,
        cat_features=cat_features
    )

    model.fit(X_train, y_train)

    # ===== Сохранение модели =====
    model_path = models_dir / 'catboost_model.cbm'

    model.save_model(str(model_path))

    print(f'Модель сохранена: {model_path}')


if __name__ == '__main__':
    train_model()