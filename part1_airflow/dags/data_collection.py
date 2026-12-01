# dags/data_collection.py

import pendulum
from airflow.decorators import dag, task


@dag(
    schedule='@once',
    start_date=pendulum.datetime(2023, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    tags=["ETL"]
)
def collect_flats_dataset():
    import pandas as pd
    from pathlib import Path

    # ===== Пути к файлам =====
    project_dir = Path(__file__).resolve().parents[2]
    tables_dir = project_dir / 'tables'

    buildings_path = tables_dir / 'sp_1_project_buildings_202402291420.csv'
    flats_path = tables_dir / 'sp_1_project_flats_202402291420.csv'

    temp_path = tables_dir / 'flats_temp.csv'
    result_path = tables_dir / 'flats_dataset.csv'

    # ===== @task №1 — подготовка директории =====
    @task()
    def create_table():
        tables_dir.mkdir(parents=True, exist_ok=True)

    # ===== @task №2 — извлечение данных =====
    @task()
    def extract():
        buildings = pd.read_csv(buildings_path)
        flats = pd.read_csv(flats_path)

        # Проверяем уникальность идентификаторов
        assert buildings['id'].is_unique
        assert flats['id'].is_unique

        # Проверяем наличие дома для каждой квартиры
        assert flats['building_id'].isin(buildings['id']).all()

        print(f'Количество домов: {len(buildings)}')
        print(f'Количество квартир: {len(flats)}')

        return {
            'buildings': str(buildings_path),
            'flats': str(flats_path)
        }

    # ===== @task №3 — трансформация =====
    @task()
    def transform(paths: dict):
        buildings = pd.read_csv(paths['buildings'])
        flats = pd.read_csv(paths['flats'])

        # Переименовываем идентификаторы
        buildings = buildings.rename(columns={'id': 'building_id'})
        flats = flats.rename(columns={'id': 'flat_id'})

        # Объединяем таблицы
        data = flats.merge(
            buildings,
            on='building_id',
            how='inner',
            validate='many_to_one'
        )

        # Проверяем отсутствие потерь при объединении
        assert len(data) == len(flats)

        print(f'Размер итогового датасета: {data.shape}')

        data.to_csv(temp_path, index=False)

        return str(temp_path)

    # ===== @task №4 — загрузка =====
    @task()
    def load(data_path: str):
        data = pd.read_csv(data_path)
        data.to_csv(result_path, index=False)

        # Удаляем промежуточный файл
        Path(data_path).unlink(missing_ok=True)

        print(f'Датасет сохранён: {result_path}')
        print(f'Количество строк: {len(data)}')

    # ===== Вызовы задач и цепочка зависимостей =====
    table = create_table()
    data = extract()
    transformed_data = transform(data)
    loaded_data = load(transformed_data)


collect_flats_dataset()