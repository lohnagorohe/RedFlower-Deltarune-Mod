from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.tree import DecisionTreeRegressor
from sklearn.tree import plot_tree


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "data" / "processed" / "train.csv"
MODEL_FILE = BASE_DIR / "models" / "red_flower_model.joblib"
TREE_FILE = BASE_DIR / "results" / "decision_tree.png"


# Входные признаки модели
FEATURES = [
    "attack_id",
    "hp_ratio",
    "previous_loss",
    "previous_damage_events",
    "average_loss",
    "history_count"
]


# Целевая величина
TARGET = "loss_ratio"


# Загрузка подготовленных данных
def load_training_data():
    data = pd.read_csv(DATA_FILE)

    # Входные данные
    X = data[FEATURES]

    # Правильные ответы
    y = data[TARGET]

    print("Количество обучающих записей:", len(data))
    print("Количество входных признаков:", len(FEATURES))

    return X, y


# Обучение регрессионного дерева
def train_model(X, y):

    model = DecisionTreeRegressor(
        max_depth=3,
        min_samples_leaf=2,
        random_state=42
    )

    # Обучаем модель
    model.fit(X, y)

    print("\nОбучение модели завершено!")
    print("Глубина дерева:", model.get_depth())
    print("Количество листьев:", model.get_n_leaves())

    return model


# Сохранение обученной модели
def save_model(model):

    MODEL_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    joblib.dump(model, MODEL_FILE)

    print("\nМодель сохранена:", MODEL_FILE)


# Визуализация дерева решений
def visualize_model(model):

    TREE_FILE.parent.mkdir(
        parents=True, exist_ok=True
    )

    plt.figure(figsize=(14, 8))

    plot_tree(
        model,
        feature_names=FEATURES,
        filled=True,
        rounded=True,
        fontsize=10,
        precision=4
    )

    plt.title("Red Flower AI - Decision Tree")

    plt.tight_layout()
    plt.savefig(TREE_FILE, dpi=200)
    plt.close()

    print("Изображение дерева сохранено:", TREE_FILE)


# Вывод значимости признаков
def show_feature_importance(model):

    print("\nЗначимость входных признаков:")

    for name, importance in zip(
        FEATURES, model.feature_importances_
    ):
        print(f"{name}: {importance:.4f}")


# Основная функция программы
def main():

    X, y = load_training_data()

    model = train_model(X, y)

    save_model(model)
    visualize_model(model)

    show_feature_importance(model)


if __name__ == "__main__":
    main()