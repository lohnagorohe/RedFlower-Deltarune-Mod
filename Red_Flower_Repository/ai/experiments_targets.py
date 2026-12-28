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
from sklearn.metrics import r2_score

from optimize_model import FEATURE_SETS


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = (
    BASE_DIR / "data" / "processed" / "dataset.csv"
)

MODELS_DIR = BASE_DIR / "models" / "experiments"
RESULTS_DIR = BASE_DIR / "results" / "experiments"


# Разделение игровых сессий
ORIGINAL_TRAIN = [1, 2, 4, 7]

EXTENDED_TRAIN = [1, 2, 4, 7, 11, 12]

ORIGINAL_TEST = [5, 6]

VOLUNTEER_TEST = [8, 9]

SPECIAL_TEST = [10]


# Максимальное суммарное здоровье команды
MAX_HP = 740


# Исследуемые целевые величины
TARGETS = [
    "loss_ratio",
    "damage_events"
]


# Гиперпараметры дерева
DEPTHS = [1, 2, 3, 4, None]

MIN_LEAF_SIZES = [1, 2, 3, 4, 5]


# Копируем предыдущие наборы признаков
# и добавляем два новых
EXPERIMENT_FEATURES = FEATURE_SETS.copy()

EXPERIMENT_FEATURES["F_damage_history"] = [
    "attack_id",
    "previous_damage_events",
    "history_count"
]

EXPERIMENT_FEATURES["G_full_history"] = [
    "attack_id",
    "previous_loss",
    "previous_damage_events",
    "average_loss",
    "history_count"
]


# Загрузка данных
def load_data():

    data = pd.read_csv(DATA_FILE)

    # Проверяем наличие необходимых сессий
    required_sessions = set(
        EXTENDED_TRAIN
        + ORIGINAL_TEST
        + VOLUNTEER_TEST
        + SPECIAL_TEST
    )

    available_sessions = set(
        data["session_id"].unique()
    )

    missing_sessions = (
        required_sessions - available_sessions
    )

    if missing_sessions:
        raise ValueError(
            f"Отсутствуют сессии: {missing_sessions}"
        )

    print("Корректных записей:", len(data))

    print("\nРаспределение данных:")

    print(
        data.groupby("session_id")
        .size()
        .to_string()
    )

    return data


# Получение записей определённых сессий
def select_sessions(data, sessions):

    selected = data[
        data["session_id"].isin(sessions)
    ]

    return selected.reset_index(drop=True)


# Расчёт метрик
def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual, predicted
    )

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    # R2 не определён для постоянной
    # целевой величины или одной записи
    if len(actual) > 1 and np.var(actual) > 0:
        r2 = r2_score(actual, predicted)
    else:
        r2 = np.nan

    return mae, rmse, r2


# Базовый прогноз по среднему значению
# для каждого типа атаки
def attack_mean_predict(train, test, target):

    means = train.groupby(
        "attack_id"
    )[target].mean()

    predictions = test["attack_id"].map(means)

    predictions = predictions.fillna(
        train[target].mean()
    )

    return predictions.to_numpy()


# Кросс-валидация базового алгоритма
def validate_baseline(data, target):

    logo = LeaveOneGroupOut()

    groups = data["session_id"]

    actual = data[target]

    predictions = np.zeros(len(data))

    for train_index, val_index in logo.split(
        data, actual, groups
    ):

        train = data.iloc[train_index]

        validation = data.iloc[val_index]

        predictions[val_index] = attack_mean_predict(
            train, validation, target
        )

    return calculate_metrics(
        actual, predictions
    )


# Кросс-валидация регрессионного дерева
def validate_tree(
    data, target, features, depth, min_leaf
):

    X = data[features]

    y = data[target]

    groups = data["session_id"]

    logo = LeaveOneGroupOut()

    predictions = np.zeros(len(data))

    for train_index, val_index in logo.split(
        X, y, groups
    ):

        model = DecisionTreeRegressor(
            max_depth=depth,
            min_samples_leaf=min_leaf,
            random_state=42
        )

        model.fit(
            X.iloc[train_index],
            y.iloc[train_index]
        )

        predictions[val_index] = model.predict(
            X.iloc[val_index]
        )

    return calculate_metrics(
        y, predictions
    )


# Подбор гиперпараметров и признаков
def optimize_tree(data, target):

    results = []

    combinations = list(product(
        EXPERIMENT_FEATURES.keys(),
        DEPTHS,
        MIN_LEAF_SIZES
    ))

    total = len(combinations)

    print("Конфигураций для проверки:", total)

    for number, combination in enumerate(
        combinations, start=1
    ):

        name, depth, min_leaf = combination

        features = EXPERIMENT_FEATURES[name]

        mae, rmse, r2 = validate_tree(
            data,
            target,
            features,
            depth,
            min_leaf
        )

        results.append({
            "feature_set": name,
            "feature_count": len(features),
            "max_depth": (
                depth if depth is not None
                else "unlimited"
            ),
            "depth_order": (
                depth if depth is not None
                else 999
            ),
            "min_samples_leaf": min_leaf,
            "CV_MAE": mae,
            "CV_RMSE": rmse,
            "CV_R2": r2
        })

        # Не выводим все 175 строк
        # для каждого эксперимента
        if number % 25 == 0 or number == total:
            print(f"Проверено: {number}/{total}")

    table = pd.DataFrame(results)

    # Округление используется только при сортировке,
    # чтобы учесть погрешности вычислений
    table["MAE_order"] = table[
        "CV_MAE"
    ].round(10)

    table = table.sort_values(
        by=[
            "MAE_order",
            "feature_count",
            "depth_order",
            "min_samples_leaf"
        ],
        ascending=[
            True,
            True,
            True,
            False
        ]
    ).reset_index(drop=True)

    table = table.drop(
        columns=["depth_order", "MAE_order"]
    )

    return table


# Обучение выбранной конфигурации
def train_best_model(data, target, best):

    features = EXPERIMENT_FEATURES[
        best["feature_set"]
    ]

    if best["max_depth"] == "unlimited":
        depth = None
    else:
        depth = int(best["max_depth"])

    model = DecisionTreeRegressor(
        max_depth=depth,
        min_samples_leaf=int(
            best["min_samples_leaf"]
        ),
        random_state=42
    )

    model.fit(
        data[features],
        data[target]
    )

    return model, features


# Оценка модели на отдельной выборке
def evaluate_model(
    model,
    features,
    train,
    test,
    target,
    experiment_name,
    test_name
):

    actual = test[target].to_numpy()

    tree_predictions = model.predict(
        test[features]
    )

    baseline_predictions = attack_mean_predict(
        train, test, target
    )

    # Сохраняем результаты каждого испытания
    predictions = test[
        ["session_id", "trial_id", "attack_id"]
    ].copy()

    predictions["actual"] = actual

    predictions["attack_mean"] = (
        baseline_predictions
    )

    predictions["decision_tree"] = (
        tree_predictions
    )

    predictions.to_csv(
        RESULTS_DIR /
        f"{experiment_name}_{test_name}_predictions.csv",
        index=False
    )

    results = []

    models = {
        "Attack Mean": baseline_predictions,
        "Decision Tree": tree_predictions
    }

    for model_name, predicted in models.items():

        mae, rmse, r2 = calculate_metrics(
            actual, predicted
        )

        results.append({
            "experiment": experiment_name,
            "target": target,
            "test_set": test_name,
            "model": model_name,
            "samples": len(test),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

    return results


# Сохранение дерева и выбранной модели
def save_model(
    model, features, target, experiment_name
):

    # Сохраняем вместе с моделью порядок признаков
    # и название прогнозируемой величины
    package = {
        "model": model,
        "features": features,
        "target": target,
        "max_hp": MAX_HP
    }

    joblib.dump(
        package,
        MODELS_DIR / f"{experiment_name}.joblib"
    )

    plt.figure(figsize=(16, 9))

    plot_tree(
        model,
        feature_names=features,
        filled=True,
        rounded=True,
        fontsize=10,
        precision=4
    )

    plt.title(experiment_name)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / f"{experiment_name}_tree.png",
        dpi=200
    )

    plt.close()


# Проведение одного полного эксперимента
def run_experiment(
    data, target, train_sessions, name
):

    print("\n" + "=" * 60)
    print("Эксперимент:", name)
    print("=" * 60)

    train = select_sessions(
        data, train_sessions
    )

    print("Целевая величина:", target)

    print("Обучающих записей:", len(train))

    print(
        "Обучающих сессий:",
        train["session_id"].nunique()
    )

    # Проверка базового алгоритма
    baseline = validate_baseline(
        train, target
    )

    # Подбор параметров только
    # на обучающих сессиях
    optimization = optimize_tree(
        train, target
    )

    optimization.to_csv(
        RESULTS_DIR / f"{name}_optimization.csv",
        index=False
    )

    best = optimization.iloc[0]

    model, features = train_best_model(
        train, target, best
    )

    print("\nЛучшая конфигурация:")

    print(best.to_string())

    print("\nЗначимость признаков:")

    for feature, importance in zip(
        features, model.feature_importances_
    ):
        print(f"{feature}: {importance:.4f}")

    # Сохраняем фактически выбранные параметры
    summary = {
        "experiment": name,
        "target": target,
        "training_samples": len(train),
        "feature_set": best["feature_set"],
        "features": ", ".join(features),
        "max_depth": best["max_depth"],
        "min_samples_leaf": best["min_samples_leaf"],
        "actual_depth": model.get_depth(),
        "leaves": model.get_n_leaves(),
        "CV_MAE": best["CV_MAE"],
        "CV_RMSE": best["CV_RMSE"],
        "baseline_CV_MAE": baseline[0],
        "baseline_CV_RMSE": baseline[1],
        "CV_improvement": (
            baseline[0] - best["CV_MAE"]
        )
    }

    save_model(
        model, features, target, name
    )

    return summary, model, features, train


# Сравнение моделей на графиках
def plot_results(results):

    for target in TARGETS:

        selected = results[
            results["target"] == target
        ].copy()

        for test_name in selected[
            "test_set"
        ].unique():

            test_results = selected[
                selected["test_set"] == test_name
            ]

            table = test_results.pivot(
                index="experiment",
                columns="model",
                values="MAE"
            )

            # Для потери здоровья переводим
            # относительную величину в проценты
            if target == "loss_ratio":
                table = table * 100
                ylabel = "MAE (percentage points)"
            else:
                ylabel = "MAE (damage events)"

            ax = table.plot(
                kind="bar",
                figsize=(10, 6),
                rot=10
            )

            ax.set_ylabel(ylabel)

            ax.set_xlabel("Experiment")

            ax.set_title(
                f"{target} - {test_name}"
            )

            ax.grid(axis="y", alpha=0.3)

            plt.tight_layout()

            plt.savefig(
                RESULTS_DIR /
                f"{target}_{test_name}_comparison.png",
                dpi=200
            )

            plt.close()


# Основная функция программы
def main():

    MODELS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    RESULTS_DIR.mkdir(
        parents=True, exist_ok=True
    )

    data = load_data()

    experiments = [
        (
            "HP_original",
            "loss_ratio",
            ORIGINAL_TRAIN
        ),
        (
            "HP_extended",
            "loss_ratio",
            EXTENDED_TRAIN
        ),
        (
            "Events_original",
            "damage_events",
            ORIGINAL_TRAIN
        ),
        (
            "Events_extended",
            "damage_events",
            EXTENDED_TRAIN
        )
    ]

    summaries = []

    trained_models = []

    # Сначала обучаем и фиксируем все модели
    # без использования тестовых выборок
    for name, target, sessions in experiments:

        summary, model, features, train = (
            run_experiment(
                data, target, sessions, name
            )
        )

        summaries.append(summary)

        trained_models.append((
            name, target, model, features, train
        ))

    summary_table = pd.DataFrame(summaries)

    summary_table.to_csv(
        RESULTS_DIR / "experiment_summary.csv",
        index=False
    )

    print("\nВсе модели обучены и сохранены!")

    # Только теперь переходим к оценке
    test_sets = {
        "original_test": ORIGINAL_TEST,
        "volunteer_test": VOLUNTEER_TEST,
        "special_test": SPECIAL_TEST
    }

    all_results = []

    for item in trained_models:

        name, target, model, features, train = item

        for test_name, sessions in test_sets.items():

            test = select_sessions(
                data, sessions
            )

            # Проверка отсутствия пересечения сессий
            if set(train["session_id"]) & set(
                test["session_id"]
            ):
                raise ValueError(
                    "Обучение и тестирование пересекаются!"
                )

            results = evaluate_model(
                model,
                features,
                train,
                test,
                target,
                name,
                test_name
            )

            all_results.extend(results)

    results_table = pd.DataFrame(all_results)

    results_table.to_csv(
        RESULTS_DIR / "experiment_metrics.csv",
        index=False
    )

    plot_results(results_table)

    print("\n" + "=" * 60)
    print("ИТОГИ ОПТИМИЗАЦИИ")
    print("=" * 60)

    print(
        summary_table[[
            "experiment",
            "feature_set",
            "actual_depth",
            "leaves",
            "CV_MAE",
            "baseline_CV_MAE"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\n" + "=" * 60)
    print("ИТОГИ ТЕСТИРОВАНИЯ")
    print("=" * 60)

    print(
        results_table
        .round(4)
        .to_string(index=False)
    )

    print("\nВсе эксперименты завершены!")

    print("Результаты:", RESULTS_DIR)


if __name__ == "__main__":
    main()
