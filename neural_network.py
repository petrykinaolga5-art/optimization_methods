import numpy as np
from typing import Tuple
from activations import sigmoid


# Прямой проход через нейронную сеть
def forward_pass(
    input_data: np.ndarray,  # Входные данные
    weights_input_hidden: np.ndarray,  # Веса входной-скрытый слой
    weights_hidden_output: np.ndarray  # Веса скрытый-выходной слой
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    hidden_input = np.dot(input_data, weights_input_hidden)  # Вход скрытого слоя
    hidden_output = sigmoid(hidden_input)  # Выход скрытого слоя
    
    output_input = np.dot(hidden_output, weights_hidden_output)  # Вход выходного слоя
    output = sigmoid(output_input)  # Финальный выход
    
    return hidden_output, output, output_input


# Инициализация весов случайными значениями
def initialize_weights(
    n_features: int,  # Количество признаков
    n_hidden: int,  # Количество нейронов в скрытом слое
    random_seed: int = 42  # Seed для воспроизводимости
) -> Tuple[np.ndarray, np.ndarray]:
    np.random.seed(random_seed)
    weights_input_hidden = np.random.uniform(-0.5, 0.5, (n_features, n_hidden))  # Веса вход-скрытый
    weights_hidden_output = np.random.uniform(-0.5, 0.5, (n_hidden, 1))  # Веса скрытый-выход
    
    return weights_input_hidden, weights_hidden_output
