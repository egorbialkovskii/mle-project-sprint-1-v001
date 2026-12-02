import pandas as pd
import yaml

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit


def split_data():
    # ===== Пути к файлам =====
    base_dir = Path(__file__).resolve().parents[1]
    project_dir = base_dir.parent

    data_dir = base_dir / 'data'

    source_path = project_dir / 'tables' / 'flats_clean.csv'
    params_path = base_dir / 'params.yaml'

    data_dir.mkdir(parents=True, exist_ok=True)

    # ===== Загрузка параметров =====
    with open(params_path, 'r') as file:
        params = yaml.safe_load(file)

    split_params = params['split']

    # ===== Загрузка данных =====
    data = pd.read_csv(source_path)

    groups = data[split_params['group_column']]

    # ===== Разделение выборки =====
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=split_params['test_size'],
        random_state=split_params['random_state']
    )

    train_idx, test_idx = next(
        splitter.split(data, groups=groups)
    )

    train = data.iloc[train_idx].copy()
    test = data.iloc[test_idx].copy()

    # ===== Проверка пересечения домов =====
    group_col = split_params['group_column']

    train_groups = set(train[group_col])
    test_groups = set(test[group_col])

    assert not train_groups.intersection(test_groups)

    # ===== Сохранение результатов =====
    train.to_csv(data_dir / 'train.csv', index=False)
    test.to_csv(data_dir / 'test.csv', index=False)

    print(f'Train: {train.shape}')
    print(f'Test: {test.shape}')
    print(f'Домов в Train: {len(train_groups)}')
    print(f'Домов в Test: {len(test_groups)}')


if __name__ == '__main__':
    split_data()