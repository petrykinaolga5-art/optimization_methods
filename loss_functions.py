import numpy as np


# Среднеквадратическая ошибка (MSE)
def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    error = y_true - y_pred  # Разность между истинными и предсказанными значениями
    return np.mean(error ** 2)  # Среднее квадратов ошибок

