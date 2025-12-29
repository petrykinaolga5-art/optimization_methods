import numpy as np
import pandas as pd
from typing import Tuple


# Загрузка данных из CSV файла
def load_data(file_path: str) -> pd.DataFrame:
    df = pd.read_csv(file_path, sep=';')  # Чтение CSV с разделителем ';'
    return df


# Подготовка признаков и меток
def prepare_features_and_labels(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    feature_columns = ['age', 'job', 'marriage', 'housing', 'salary']  # Названия признаков
    X = df[feature_columns].values  # Признаки
    y = df['solution'].values.astype(float)  # Метки (целевая переменная)
    
    return X, y


# Нормализация признаков (приведение к единому масштабу)
def normalize_features(X: np.ndarray, X_mean: np.ndarray = None, X_std: np.ndarray = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if X_mean is None:
        X_mean = X.mean(axis=0)  # Среднее значение признаков
    if X_std is None:
        X_std = X.std(axis=0) + 1e-8  # Стандартное отклонение
    
    X_normalized = (X - X_mean) / X_std  # Нормализованные данные
    
    return X_normalized, X_mean, X_std


# Разделение данных на обучающую и тестовую выборки
def split_train_test(
    X: np.ndarray,  # Признаки
    y: np.ndarray,  # Метки
    test_size: float = 0.2,  # Доля тестовой выборки
    random_seed: int = 42  # Seed для воспроизводимости
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_samples = len(X)  # Количество образцов
    
    if n_samples < 2:
        raise ValueError(f"Недостаточно данных для разделения. Найдено только {n_samples} образцов.")
    
    n_test = max(1, int(n_samples * test_size))  # Размер тестовой выборки
    n_test = min(n_test, n_samples - 1)
    
    np.random.seed(random_seed)
    indices = np.random.permutation(n_samples)  # Перемешанные индексы
    
    test_indices = indices[:n_test]  # Индексы тестовой выборки
    train_indices = indices[n_test:]  # Индексы обучающей выборки
    
    X_train = X[train_indices]  # Обучающие признаки
    y_train = y[train_indices]  # Обучающие метки
    X_test = X[test_indices]  # Тестовые признаки
    y_test = y[test_indices]  # Тестовые метки
    
    return X_train, y_train, X_test, y_test


# Полная загрузка и подготовка данных
def load_and_prepare_data(
    file_path: str,  # Путь к файлу
    test_size: float = 0.2  # Доля тестовой выборки
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = load_data(file_path)
    df_with_solution = df.dropna(subset=['solution']).copy()  # Удаление строк без меток
    X, y = prepare_features_and_labels(df_with_solution)
    
    df_all = df[['age', 'job', 'marriage', 'housing', 'salary']].values
    X_mean = df_all.mean(axis=0)  # Среднее для нормализации
    X_std = df_all.std(axis=0) + 1e-8  # Стандартное отклонение для нормализации
    
    X_normalized, _, _ = normalize_features(X, X_mean, X_std)
    
    X_train, y_train, X_test, y_test = split_train_test(
        X_normalized, y, test_size
    )
    
    return X_train, y_train, X_test, y_test, X_mean, X_std

