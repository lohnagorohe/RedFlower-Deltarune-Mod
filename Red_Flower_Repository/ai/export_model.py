from pathlib import Path
from itertools import product

import pandas as pd
import joblib

from sklearn.tree import _tree


# Пути к файлам проекта
BASE_DIR = Path(__file__).resolve().parent

MODEL_FILE = (
    BASE_DIR
    / "models"
    / "experiments"
    / "Events_extended.joblib"
)

EXPORT_DIR = BASE_DIR / "export"

GML_FILE = EXPORT_DIR / "red_flower_model.gml"

TEST_FILE = EXPORT_DIR / "model_test_vectors.csv"

GML_TEST_FILE = EXPORT_DIR / "red_flower_model_test.gml"


# Соответствие признаков Python переменным GML
GML_VARIABLES = {
    "attack_id": "_attack_id",
    "previous_damage_events": "_previous_damage_events",
    "history_count": "_history_count"
}


# Загрузка обученной модели
def load_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_FILE}"
        )

    package = joblib.load(MODEL_FILE)

    model = package["model"]
    features = package["features"]
    target = package["target"]

    # Проверяем назначение модели
    if target != "damage_events":
        raise ValueError(
            "Модель прогнозирует другую величину!"
        )

    # Проверяем соответствие входных признаков
    if set(features) != set(GML_VARIABLES):
        raise ValueError(
            "Набор признаков модели изменился!"
        )

    print("Модель успешно загружена!")

    print("Целевая величина:", target)

    print("Входные признаки:", features)

    print("Глубина дерева:", model.get_depth())

    print("Количество листьев:", model.get_n_leaves())

    return model, features


# Преобразование числа в строку
# с сохранением точности модели
def format_number(value):

    return repr(float(value))


# Рекурсивное преобразование узлов дерева в GML
def export_node(model, features, node_id, level):

    tree = model.tree_

    indent = "    " * level

    # Если текущий узел является листом,
    # возвращаем значение прогноза
    if tree.children_left[node_id] == _tree.TREE_LEAF:

        value = tree.value[node_id][0][0]

        return [
            indent + f"return {format_number(value)};"
        ]

    # Определяем признак текущего условия
    feature_index = tree.feature[node_id]

    feature_name = features[feature_index]

    variable = GML_VARIABLES[feature_name]

    # Получаем обученное пороговое значение
    threshold = format_number(
        tree.threshold[node_id]
    )

    left_node = tree.children_left[node_id]

    right_node = tree.children_right[node_id]

    lines = []

    # Левая ветвь дерева
    lines.append(
        indent + f"if ({variable} <= {threshold})"
    )

    lines.append(indent + "{")

    lines.extend(
        export_node(
            model,
            features,
            left_node,
            level + 1
        )
    )

    lines.append(indent + "}")

    # Правая ветвь дерева
    lines.append(indent + "else")

    lines.append(indent + "{")

    lines.extend(
        export_node(
            model,
            features,
            right_node,
            level + 1
        )
    )

    lines.append(indent + "}")

    return lines


# Генерация полной функции GML
def export_model(model, features):

    lines = [
        "// Red Flower AI",
        "// Automatically exported regression tree",
        "// Model: Events_extended",
        "// Target: damage_events",
        "",
        "function rf_predict_events(",
        "    _attack_id,",
        "    _previous_damage_events,",
        "    _history_count",
        ")",
        "{"
    ]

    # Начинаем обход с корневого узла
    lines.extend(
        export_node(
            model,
            features,
            node_id=0,
            level=1
        )
    )

    lines.append("}")

    gml_code = "\n".join(lines)

    GML_FILE.write_text(
        gml_code,
        encoding="utf-8"
    )

    print("\nМодель экспортирована:")

    print(GML_FILE)

    return gml_code


# Формирование контрольных входных данных
def create_test_vectors(model, features):

    rows = []

    # Проверяем обе доступные атаки,
    # разные размеры истории и количество
    # предыдущих операций нанесения урона
    combinations = product(
        [10, 11],
        range(4),
        range(11)
    )

    for attack_id, history_count, previous_events in (
        combinations
    ):

        # При пустой истории предыдущих
        # операций нанесения урона быть не может
        if history_count == 0 and previous_events != 0:
            continue

        rows.append({
            "attack_id": attack_id,
            "previous_damage_events": previous_events,
            "history_count": history_count
        })

    data = pd.DataFrame(rows)

    # Получаем эталонные прогнозы Python
    data["expected_events"] = model.predict(
        data[features]
    )

    data.to_csv(
        TEST_FILE,
        index=False
    )

    print("\nКонтрольных примеров:", len(data))

    print("Контрольные примеры сохранены:")

    print(TEST_FILE)

    return data


# Генерация кода проверки модели в игре
def export_test_code(data):

    lines = [
        "// Red Flower AI - model verification",
        "",
        "var _rf_test_actual = 0;",
        "var _rf_test_errors = 0;",
        ""
    ]

    # Допустимая погрешность сравнения
    tolerance = "0.000001"

    for number, row in enumerate(
        data.itertuples(index=False),
        start=1
    ):

        attack = row.attack_id

        events = row.previous_damage_events

        history = row.history_count

        expected = format_number(
            row.expected_events
        )

        lines.append(
            f"// Test {number}"
        )

        lines.append(
            "_rf_test_actual = "
            f"rf_predict_events({attack}, "
            f"{events}, {history});"
        )

        lines.append(
            "if (abs(_rf_test_actual - "
            f"{expected}) > {tolerance})"
        )

        lines.append("{")

        lines.append(
            "    _rf_test_errors += 1;"
        )

        lines.append(
            f'    show_debug_message("RF test '
            f'{number} FAILED: " '
            '+ string(_rf_test_actual));'
        )

        lines.append("}")

        lines.append("")

    lines.append(
        'show_debug_message("RF tests passed: " '
        f'+ string({len(data)} - _rf_test_errors) '
        f'+ "/{len(data)}");'
    )

    GML_TEST_FILE.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nКод проверки GML сохранён:")

    print(GML_TEST_FILE)


# Вывод нескольких контрольных прогнозов
def show_examples(model, features):

    examples = []

    for previous_events in [0, 1, 2, 3, 4]:

        for attack_id in [10, 11]:

            examples.append({
                "attack_id": attack_id,
                "previous_damage_events": previous_events,
                "history_count": 3
            })

    data = pd.DataFrame(examples)

    data["predicted_events"] = model.predict(
        data[features]
    )

    print("\nПримеры прогнозирования:")

    print(
        data.round(4).to_string(index=False)
    )


# Основная функция программы
def main():

    EXPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    model, features = load_model()

    gml_code = export_model(
        model, features
    )

    test_vectors = create_test_vectors(
        model, features
    )

    export_test_code(test_vectors)

    show_examples(model, features)

    print("\n" + "=" * 50)

    print("СГЕНЕРИРОВАННЫЙ GML-КОД")

    print("=" * 50)

    print(gml_code)

    print("\nЭкспорт успешно завершён!")


if __name__ == "__main__":
    main()
