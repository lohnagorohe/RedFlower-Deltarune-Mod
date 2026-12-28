from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from train_model import FEATURES, TARGET


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data" / "processed" / "train.csv"
TEST_FILE = BASE_DIR / "data" / "processed" / "test.csv"

MODEL_FILE = BASE_DIR / "models" / "red_flower_model.joblib"

RESULTS_DIR = BASE_DIR / "results"

MAX_HP = 740


# Загрузка обучающих и тестовых данных
def load_data():

    train = pd.read_csv(TRAIN_FILE)
    test = pd.read_csv(TEST_FILE)

    print("Обучающих записей:", len(train))
    print("Тестовых записей:", len(test))

    return train, test


# Прогноз общего среднего
def predict_global_mean(train, test):

    mean_loss = train[TARGET].mean()

    predictions = np.full(
        len(test), mean_loss
    )

    return predictions


# Прогноз среднего значения по типу атаки
def predict_attack_mean(train, test):

    attack_means = train.groupby(
        "attack_id"
    )[TARGET].mean()

    predictions = test["attack_id"].map(
        attack_means
    )

    # Если атака отсутствовала при обучении,
    # используем общее среднее
    predictions = predictions.fillna(
        train[TARGET].mean()
    )

    return predictions.to_numpy()


# Прогноз обученного регрессионного дерева
def predict_tree(test):

    model = joblib.load(MODEL_FILE)

    X = test[FEATURES]

    predictions = model.predict(X)

    return predictions


# Расчёт показателей качества
def calculate_metrics(name, actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # R2 не определяется для одного наблюдения
    # или постоянной целевой величины
    if len(actual) >= 2 and actual.nunique() > 1:
        r2 = r2_score(actual, predicted)
    else:
        r2 = np.nan

    return {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAE_HP": mae * MAX_HP,
        "RMSE_HP": rmse * MAX_HP
    }


# Сравнение моделей
def evaluate_models(train, test):

    actual = test[TARGET]

    predictions = {
        "Global Mean": predict_global_mean(
            train, test
        ),

        "Attack Mean": predict_attack_mean(
            train, test
        ),

        "Decision Tree": predict_tree(test)
    }

    results = []

    for name, predicted in predictions.items():

        metrics = calculate_metrics(
            name, actual, predicted
        )

        results.append(metrics)

    metrics_table = pd.DataFrame(results)

    return metrics_table, predictions


# Сохранение результатов
def save_results(test, metrics, predictions):

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Сохраняем показатели качества
    metrics.to_csv(
        RESULTS_DIR / "model_metrics.csv",
        index=False
    )

    # Сохраняем прогнозы для каждого испытания
    table = test[[
        "session_id",
        "trial_id",
        "attack_id",
        TARGET
    ]].copy()

    for name, predicted in predictions.items():
        table[name] = predicted

    table.to_csv(
        RESULTS_DIR / "predictions.csv",
        index=False
    )


# График сравнения ошибок
def plot_metrics(metrics):

    positions = np.arange(len(metrics))

    width = 0.35

    plt.figure(figsize=(10, 6))

    plt.bar(
        positions - width / 2,
        metrics["MAE"] * 100,
        width,
        label="MAE"
    )

    plt.bar(
        positions + width / 2,
        metrics["RMSE"] * 100,
        width,
        label="RMSE"
    )

    plt.xticks(
        positions, metrics["model"]
    )

    plt.ylabel("Error (percentage points)")
    plt.title("Red Flower AI - Model Comparison")

    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "model_comparison.png",
        dpi=200
    )

    plt.close()


# График фактических и прогнозируемых значений
def plot_predictions(test, predictions):

    trials = range(1, len(test) + 1)

    plt.figure(figsize=(12, 6))

    plt.plot(
        trials,
        test[TARGET] * 100,
        marker="o",
        linewidth=2,
        label="Actual HP loss"
    )

    for name, predicted in predictions.items():

        plt.plot(
            trials,
            predicted * 100,
            marker="o",
            linestyle="--",
            label=name
        )

    plt.xlabel("Trial")
    plt.ylabel("HP loss (%)")

    plt.title("Actual and Predicted HP Loss")

    plt.xticks(list(trials))
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "prediction_comparison.png",
        dpi=200
    )

    plt.close()


# Основная функция программы
def main():

    train, test = load_data()

    if train.empty:
        print("Обучающая выборка пуста!")
        return

    if test.empty:
        print("\nТестовая выборка пока пуста.")
        print("Оценка модели будет доступна")
        print("после сбора тестовых сессий.")
        return

    # Проверяем отсутствие общих сессий
    train_sessions = set(train["session_id"])
    test_sessions = set(test["session_id"])

    if train_sessions & test_sessions:
        raise ValueError(
            "Обучающие и тестовые сессии пересекаются!"
        )

    # Сравниваем модели
    metrics, predictions = evaluate_models(
        train, test
    )

    print("\nРезультаты оценки моделей:")

    print(metrics.round(4).to_string(index=False))

    # Сохраняем результаты и графики
    save_results(test, metrics, predictions)

    plot_metrics(metrics)
    plot_predictions(test, predictions)

    print("\nОценка модели завершена!")
    print("Результаты сохранены:", RESULTS_DIR)


if __name__ == "__main__":
    main()
