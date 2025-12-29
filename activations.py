import numpy as np


# Сигмоидная функция активации
def sigmoid(x: np.ndarray) -> np.ndarray:
    clipped_x = np.clip(x, -250, 250)  # Ограничение для предотвращения переполнения
    return 1 / (1 + np.exp(-clipped_x))


# Производная сигмоиды (нужна для обратного распространения)
def sigmoid_derivative(x: np.ndarray) -> np.ndarray:
    s = sigmoid(x)  # Значение сигмоиды
    return s * (1 - s)  # Производная

