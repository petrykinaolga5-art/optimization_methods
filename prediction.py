import numpy as np
from typing import Tuple
from neural_network import forward_pass
from loss_functions import mean_squared_error


# Предсказание для одного клиента
def neural_network_predict(
    weights: Tuple[np.ndarray, np.ndarray],  # Обученные веса
    client_data: np.ndarray  # Данные клиента
) -> float:
    weights_input_hidden, weights_hidden_output = weights  # Распаковка весов
    
    _, output, _ = forward_pass(
        client_data,
        weights_input_hidden,
        weights_hidden_output
    )
    
    return float(output[0])  # Вероятность выдачи кредита


# Оценка модели на тестовой выборке
def evaluate_on_test_set(
    weights: Tuple[np.ndarray, np.ndarray],  # Обученные веса
    test_data: np.ndarray,  # Тестовые данные
    test_labels: np.ndarray  # Тестовые метки
) -> float:
    predictions = []  # Список предсказаний
    
    for i in range(len(test_data)):
        prediction = neural_network_predict(weights, test_data[i])  # Прогноз для каждого клиента
        predictions.append(prediction)
    
    predictions = np.array(predictions)  # Преобразование в массив
    average_error = mean_squared_error(test_labels, predictions)  # Средняя ошибка
    
    return average_error

