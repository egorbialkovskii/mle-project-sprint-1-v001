import pandas as pd
import yaml

from pathlib import Path


def preprocess_data(data, params):
    data = data.copy()

    # ===== Удаление лишних признаков =====
    data = data.drop(columns=params['drop_columns'])

    # ===== Категориальные признаки =====
    for col in params['categorical_features']:
        data[col] = data[col].astype(str)

    # ===== Бинарные признаки =====
    for col in params['boolean_features']:
        data[col] = data[col].astype(int)

    return data


def preprocess():
    # ===== Пути к файлам =====
    base_dir = Path(__file__).resolve().parents[1]
    data_dir = base_dir / 'data'

    # ===== Загрузка параметров =====
    with open(base_dir / 'params.yaml', 'r') as file:
        params = yaml.safe_load(file)

    preprocessing_params = params['preprocessing']

    # ===== Загрузка данных =====
    train = pd.read_csv(data_dir / 'train.csv')
    test = pd.read_csv(data_dir / 'test.csv')

    # ===== Предобработка =====
    train = preprocess_data(train, preprocessing_params)
    test = preprocess_data(test, preprocessing_params)

    # ===== Сохранение результатов =====
    train.to_csv(data_dir / 'train_processed.csv', index=False)
    test.to_csv(data_dir / 'test_processed.csv', index=False)

    print(f'Train processed: {train.shape}')
    print(f'Test processed: {test.shape}')


if __name__ == '__main__':
    preprocess()