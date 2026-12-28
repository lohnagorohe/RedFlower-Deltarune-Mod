from pathlib import Path
from itertools import product

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error

from train_model import TARGET


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

TRAIN_FILE = BASE_DIR / "data" / "processed" / "train.csv"

MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MAX_HP = 740


# Проверяемые гиперпараметры
DEPTHS = [1, 2, 3, 4]
MIN_LEAF_SIZES = [2, 3, 4, 5]


# Наборы входных признаков
FEATURE_SETS = {
    "A_attack": [
        "attack_id"
    ],

    "B_attack_hp": [
        "attack_id",
        "hp_ratio"
    ],

    "C_attack_history": [
        "attack_id",
        "previous_loss",
        "average_loss",
        "history_count"
    ],

    "D_hp_history": [
        "attack_id",
        "hp_ratio",
        "previous_loss",
        "average_loss",
        "history_count"
    ],

    "E_all_features": [
        "attack_id",
        "hp_ratio",
        "previous_loss",
        "previous_damage_events",
        "average_loss",
        "history_count"
    ]
}


# Загрузка обучающих данных
def load_data():

    data = pd.read_csv(TRAIN_FILE)

    if data.empty:
        raise ValueError("Обучающая выборка пуста!")

    if data["session_id"].nunique() < 2:
        raise ValueError(
            "Недостаточно независимых сессий!"
        )

    print("Обучающих записей:", len(data))
    print("Игровых сессий:", data["session_id"].nunique())

    return data


# Проверка одной конфигурации дерева
def validate_model(data, features, depth, min_leaf):

    X = data[features]
    y = data[TARGET]

    groups = data["session_id"]

    # Исключаем по одной игровой сессии
    logo = LeaveOneGroupOut()

    # Сохраняем прогнозы для всех проверочных записей
    predictions = np.zeros(len(data))

    for train_index, val_index in logo.split(X, y, groups):

        X_train = X.iloc[train_index]
        y_train = y.iloc[train_index]

        X_val = X.iloc[val_index]

        # Создаём новую модель для каждой проверки
        model = DecisionTreeRegressor(
            max_depth=depth,
            min_samples_leaf=min_leaf,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions[val_index] = model.predict(X_val)

    # Рассчитываем ошибки на проверочных данных
    mae = mean_absolute_error(y, predictions)

    rmse = np.sqrt(
        mean_squared_error(y, predictions)
    )

    return mae, rmse


# Проверка базового алгоритма Attack Mean
def validate_baseline(data):

    logo = LeaveOneGroupOut()

    groups = data["session_id"]

    actual = data[TARGET]

    predictions = np.zeros(len(data))

    for train_index, val_index in logo.split(
        data, actual, groups
    ):

        train = data.iloc[train_index]
        val = data.iloc[val_index]

        # Средние рассчитываются только
        # по обучающей части каждой проверки
        attack_means = train.groupby(
            "attack_id"
        )[TARGET].mean()

        predicted = val["attack_id"].map(
            attack_means
        )

        predicted = predicted.fillna(
            train[TARGET].mean()
        )

        predictions[val_index] = predicted.to_numpy()

    mae = mean_absolute_error(actual, predictions)

    rmse = np.sqrt(
        mean_squared_error(actual, predictions)
    )

    return mae, rmse


# Перебор всех конфигураций
def optimize_model(data):

    results = []

    combinations = list(product(
        FEATURE_SETS.keys(),
        DEPTHS,
        MIN_LEAF_SIZES
    ))

    total = len(combinations)

    print("\nКоличество конфигураций:", total)

    for number, combination in enumerate(
        combinations, start=1
    ):

        name, depth, min_leaf = combination

        features = FEATURE_SETS[name]

        mae, rmse = validate_model(
            data,
            features,
            depth,
            min_leaf
        )

        results.append({
            "feature_set": name,
            "feature_count": len(features),
            "max_depth": depth,
            "min_samples_leaf": min_leaf,
            "CV_MAE": mae,
            "CV_RMSE": rmse,
            "CV_MAE_HP": mae * MAX_HP,
            "CV_RMSE_HP": rmse * MAX_HP
        })

        print(
            f"[{number}/{total}] "
            f"{name}, depth={depth}, "
            f"leaf={min_leaf}: MAE={mae:.4f}"
        )

    table = pd.DataFrame(results)

    # При одинаковой ошибке предпочитаем
    # меньшее количество признаков
    # и меньшую максимальную глубину
    table = table.sort_values(
        by=[
            "CV_MAE",
            "feature_count",
            "max_depth",
            "min_samples_leaf"
        ],
        ascending=[
            True,
            True,
            True,
            False
        ]
    ).reset_index(drop=True)

    return table


# Обучение лучшей конфигурации
def train_best_model(data, best):

    features = FEATURE_SETS[best["feature_set"]]

    model = DecisionTreeRegressor(
        max_depth=int(best["max_depth"]),
        min_samples_leaf=int(
            best["min_samples_leaf"]
        ),
        random_state=42
    )

    X = data[features]
    y = data[TARGET]

    model.fit(X, y)

    return model, features


# Сохранение модели и результатов
def save_results(model, features, results, baseline):

    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    # Сохраняем оптимизированную модель отдельно
    joblib.dump(
        model,
        MODELS_DIR / "red_flower_optimized.joblib"
    )

    # Сохраняем результаты всех 80 конфигураций
    results.to_csv(
        RESULTS_DIR / "optimization_results.csv",
        index=False
    )

    # Сохраняем параметры лучшей модели
    best = results.head(1).copy()

    best["features"] = ", ".join(features)

    best["baseline_CV_MAE"] = baseline[0]
    best["baseline_CV_RMSE"] = baseline[1]

    best.to_csv(
        RESULTS_DIR / "best_parameters.csv",
        index=False
    )

    # Визуализация оптимизированного дерева
    plt.figure(figsize=(14, 8))

    plot_tree(
        model,
        feature_names=features,
        filled=True,
        rounded=True,
        fontsize=10,
        precision=4
    )

    plt.title(
        "Red Flower AI - Optimized Decision Tree"
    )

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "optimized_tree.png",
        dpi=200
    )

    plt.close()


# Сравнение наборов входных признаков
def plot_feature_sets(results, baseline):

    best_by_set = results.groupby(
        "feature_set"
    )["CV_MAE"].min()

    plt.figure(figsize=(12, 6))

    plt.bar(
        best_by_set.index,
        best_by_set.values * 100
    )

    # Ошибка базового алгоритма
    plt.axhline(
        baseline[0] * 100,
        linestyle="--",
        label="Attack Mean"
    )

    plt.xlabel("Feature set")
    plt.ylabel("CV MAE (percentage points)")

    plt.title(
        "Red Flower AI - Feature Set Comparison"
    )

    plt.xticks(rotation=15)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "feature_set_comparison.png",
        dpi=200
    )

    plt.close()


# Основная функция программы
def main():

    data = load_data()

    # Проверяем базовый алгоритм
    baseline = validate_baseline(data)

    print("\nБазовый алгоритм Attack Mean:")

    print(f"CV MAE: {baseline[0]:.4f}")
    print(f"CV RMSE: {baseline[1]:.4f}")

    # Подбираем параметры дерева
    results = optimize_model(data)

    print("\nДесять лучших конфигураций:")

    print(
        results.head(10)
        .round(4)
        .to_string(index=False)
    )

    best = results.iloc[0]

    print("\nЛучшая конфигурация:")

    print(best.to_string())

    # Обучаем выбранную модель
    model, features = train_best_model(
        data, best
    )

    print("\nОптимизированная модель:")

    print("Глубина дерева:", model.get_depth())
    print("Количество листьев:", model.get_n_leaves())

    print("\nЗначимость признаков:")

    for name, importance in zip(
        features, model.feature_importances_
    ):
        print(f"{name}: {importance:.4f}")

    # Сравниваем с базовым алгоритмом
    improvement = (
        baseline[0] - best["CV_MAE"]
    )

    print("\nСравнение с Attack Mean:")

    print(
        f"Разница MAE: "
        f"{improvement * 100:.2f} п. п."
    )

    if improvement > 0:
        print("Дерево показало меньшую ошибку.")
    elif improvement < 0:
        print("Базовый алгоритм оказался точнее.")
    else:
        print("Ошибки моделей совпадают.")

    # Сохраняем результаты
    save_results(
        model, features, results, baseline
    )

    plot_feature_sets(results, baseline)

    print("\nОптимизация завершена!")
    print("Результаты сохранены:", RESULTS_DIR)


if __name__ == "__main__":
    main()