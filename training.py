import numpy as np
from typing import Tuple, Optional
from activations import sigmoid_derivative
from loss_functions import mean_squared_error
from neural_network import forward_pass, initialize_weights


# Обучение нейронной сети методом градиентного спуска
def train_neural_network(
    training_data: np.ndarray,  # Обучающие данные
    training_labels: np.ndarray,  # Обучающие метки
    learning_rate: float,  # Скорость обучения
    error_threshold: Optional[float] = None,  # Порог ошибки для остановки
    max_epochs: Optional[int] = None,  # Максимальное число эпох
    hidden_neurons: int = 5,  # Количество нейронов в скрытом слое
    random_seed: int = 42  # Seed для воспроизводимости
) -> Tuple[np.ndarray, np.ndarray]:
    if error_threshold is None and max_epochs is None:
        raise ValueError("Необходимо указать либо error_threshold, либо max_epochs")
    
    n_samples, n_features = training_data.shape  # Размеры данных
    
    weights_input_hidden, weights_hidden_output = initialize_weights(
        n_features, hidden_neurons, random_seed
    )
    
    epoch = 0  # Счетчик эпох
    while True:
        hidden_output, output, output_input = forward_pass(
            training_data,
            weights_input_hidden,
            weights_hidden_output
        )
        
        output_flat = output.flatten()  # Преобразование в одномерный массив
        error = mean_squared_error(training_labels, output_flat)  # Вычисление ошибки
        
        if error_threshold is not None and error <= error_threshold:
            print(f"Обучение остановлено по достижению порога ошибки: {error:.6f} <= {error_threshold}")
            break
        
        if max_epochs is not None and epoch >= max_epochs:
            print(f"Обучение остановлено по достижению максимального числа эпох: {epoch}")
            break
        
        output_error = training_labels - output_flat  # Ошибка выходного слоя
        output_delta = output_error * sigmoid_derivative(output_input).flatten()  # Дельта выходного слоя
        
        hidden_error = np.dot(output_delta.reshape(-1, 1), weights_hidden_output.T)  # Ошибка скрытого слоя
        hidden_delta = hidden_error * sigmoid_derivative(
            np.dot(training_data, weights_input_hidden)
        )  # Дельта скрытого слоя
        
        weights_hidden_output += learning_rate * np.dot(
            hidden_output.T, 
            output_delta.reshape(-1, 1)
        )  # Обновление весов скрытый-выход
        
        weights_input_hidden += learning_rate * np.dot(
            training_data.T, 
            hidden_delta
        )  # Обновление весов вход-скрытый
        
        epoch += 1
        
        if epoch % 100 == 0:
            print(f"Эпоха {epoch}, Ошибка: {error:.6f}")
    
    print(f"Обучение завершено. Финальная ошибка: {error:.6f}, Эпох: {epoch}")
    
    return (weights_input_hidden, weights_hidden_output)

