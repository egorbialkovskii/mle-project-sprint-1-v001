# dags/clean_flats.py

import pendulum
from airflow.decorators import dag, task


@dag(
    schedule='@once',
    start_date=pendulum.datetime(2023, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["ETL"]
)
def clean_flats_dataset():
    import pandas as pd
    import numpy as np
    from pathlib import Path

    # ===== Пути к файлам =====
    project_dir = Path(__file__).resolve().parents[2]
    tables_dir = project_dir / 'tables'

    source_path = tables_dir / 'flats_dataset.csv'
    temp_path = tables_dir / 'flats_clean_temp.csv'
    result_path = tables_dir / 'flats_clean.csv'

    # ===== Вспомогательные функции очистки =====
    def remove_duplicates(data):
        data = data.copy()

        feature_cols = data.columns.drop('flat_id').tolist()

        data = data.drop_duplicates(
            subset=feature_cols,
            keep='first'
        )

        return data.reset_index(drop=True)

    def handle_missing_values(data):
        data = data.copy()

        cols = ['kitchen_area', 'living_area']
        data[cols] = data[cols].replace(0, np.nan)

        return data

    def remove_outliers(data):
        data = data.copy()

        # Исправление ошибки высоты потолков
        data['ceiling_height'] = (
            data['ceiling_height'].replace(27, 2.7)
        )

        # Стоимость квадратного метра
        price_per_m2 = data['price'] / data['total_area']

        # Проверка допустимых диапазонов
        valid_price = data['price'].between(
            1_000_000, 1_000_000_000
        )

        valid_price_per_m2 = price_per_m2.between(
            30_000, 3_000_000
        )

        valid_area = data['total_area'].between(10, 1000)

        valid_ceiling = data['ceiling_height'].between(2, 8)

        # Проверка согласованности площадей
        valid_kitchen = (
            data['kitchen_area'].fillna(0)
            <= data['total_area']
        )

        valid_living = (
            data['living_area'].fillna(0)
            <= data['total_area']
        )

        valid_area_sum = (
            data['kitchen_area'].fillna(0)
            + data['living_area'].fillna(0)
            <= data['total_area'] + 0.01
        )

        mask = (
            valid_price &
            valid_price_per_m2 &
            valid_area &
            valid_ceiling &
            valid_kitchen &
            valid_living &
            valid_area_sum
        )

        data = data[mask]

        return data.reset_index(drop=True)

    # ===== @task №1 — подготовка директории =====
    @task()
    def create_table():
        tables_dir.mkdir(parents=True, exist_ok=True)

    # ===== @task №2 — извлечение данных =====
    @task()
    def extract():
        data = pd.read_csv(source_path)

        print(f'Исходный размер датасета: {data.shape}')

        return str(source_path)

    # ===== @task №3 — трансформация =====
    @task()
    def transform(data_path: str):
        data = pd.read_csv(data_path)

        initial_count = len(data)

        # Удаление дубликатов
        data = remove_duplicates(data)
        after_duplicates = len(data)

        # Обработка скрытых пропусков
        data = handle_missing_values(data)

        # Удаление выбросов
        data = remove_outliers(data)
        after_outliers = len(data)

        print(f'Исходное количество строк: {initial_count}')

        print(
            f'Удалено дубликатов: '
            f'{initial_count - after_duplicates}'
        )

        print(
            f'Удалено выбросов: '
            f'{after_duplicates - after_outliers}'
        )

        print(f'Итоговое количество строк: {len(data)}')

        print(
            f'Сохранено данных: '
            f'{len(data) / initial_count * 100:.2f}%'
        )

        data.to_csv(temp_path, index=False)

        return str(temp_path)

    # ===== @task №4 — загрузка =====
    @task()
    def load(data_path: str):
        data = pd.read_csv(data_path)

        data.to_csv(result_path, index=False)

        # Удаление промежуточного файла
        Path(data_path).unlink(missing_ok=True)

        print(f'Датасет сохранён: {result_path}')
        print(f'Размер датасета: {data.shape}')

    # ===== Вызовы задач и цепочка зависимостей =====
    table = create_table()
    data = extract()
    transformed_data = transform(data)
    load(transformed_data)


clean_flats_dataset()