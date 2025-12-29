from data_processing import load_and_prepare_data
from training import train_neural_network
from prediction import neural_network_predict, evaluate_on_test_set


# Главная функция программы
def main():
    print("=" * 60)
    print("Обучение нейронной сети для прогнозирования выдачи кредита")
    print("=" * 60)
    
    print("\n1. Загрузка и подготовка данных...")
    X_train, y_train, X_test, y_test, X_mean, X_std = load_and_prepare_data(
        'task_dataset100.csv'
    )
    print(f"   Обучающая выборка: {len(X_train)} образцов")
    print(f"   Тестовая выборка: {len(X_test)} образцов")
    
    learning_rate = 0.1  # Скорость обучения
    error_threshold = 0.01  # Порог ошибки для остановки
    max_epochs = 1000  # Максимальное число эпох
    
    print(f"\n2. Параметры обучения:")
    print(f"   Скорость обучения (learning_rate): {learning_rate}")
    print(f"   Порог ошибки: {error_threshold}")
    print(f"   Максимальное число эпох: {max_epochs}")
    
    print(f"\n3. Обучение нейронной сети...")
    weights = train_neural_network(
        training_data=X_train,  # Обучающие данные
        training_labels=y_train,  # Обучающие метки
        learning_rate=learning_rate,
        error_threshold=error_threshold,
        max_epochs=max_epochs,
        hidden_neurons=5  # Количество нейронов в скрытом слое
    )
    
    print(f"\n4. Тестирование на тестовой выборке...")
    test_error = evaluate_on_test_set(weights, X_test, y_test)  # Оценка на тесте
    print(f"   Средняя ошибка (MSE) на тестовой выборке: {test_error:.6f}")
    
    print(f"\n5. Примеры предсказаний для нескольких клиентов:")
    print("-" * 60)
    for i in range(min(5, len(X_test))):
        prediction = neural_network_predict(weights, X_test[i])  # Прогноз для клиента
        actual = y_test[i]  # Фактическое значение
        
        print(f"   Клиент {i+1}:")
        print(f"     Фактическое значение: {actual}")
        print(f"     Прогноз (вероятность): {prediction:.4f}")
        print(f"     Округленный прогноз: {round(prediction)}")
        print()
    
    print("=" * 60)
    print("Работа завершена!")
    print("=" * 60)


if __name__ == "__main__":
    main()
