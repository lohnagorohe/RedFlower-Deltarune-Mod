from pathlib import Path
import pandas as pd


# Пути к папкам проекта
BASE_DIR = Path(__file__).resolve().parent

RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"


# Названия столбцов исходных CSV
COLUMNS = [
    "phase",
    "turn",
    "attack_id",
    "kris_before",
    "susie_before",
    "ralsei_before",
    "kris_after",
    "susie_after",
    "ralsei_after",
    "hp_before",
    "hp_after",
    "hp_lost",
    "duration_ms",
    "damage_events",
    "previous_loss",
    "previous_damage_events",
    "average_loss",
    "history_count",
    "loss_ratio"
]


# Параметры эксперимента
ALLOWED_ATTACKS = [10, 11]

MAX_HP = 740

# Номера обучающих и тестовых сессий
TRAIN_SESSIONS = [1, 2, 4, 7, 11, 12]
TEST_SESSIONS = [5, 6, 8, 9]


# Загрузка одной игровой сессии
def load_session(file_path):

    data = pd.read_csv(file_path, header=None)

    # Проверяем количество столбцов
    if data.shape[1] != len(COLUMNS):
        raise ValueError(
            f"Неверное количество столбцов: {file_path.name}"
        )

    data.columns = COLUMNS

    # Получаем номер сессии из имени файла
    session_id = int(file_path.stem.split("_")[1])

    data["session_id"] = session_id

    # Номер исходной записи внутри сессии
    data["trial_id"] = range(1, len(data) + 1)

    print(
        f"{file_path.name}: "
        f"загружено записей — {len(data)}"
    )

    return data


# Загрузка всех игровых сессий
def load_data():

    files = sorted(RAW_DIR.glob("session_*.csv"))

    if not files:
        raise FileNotFoundError(
            "Файлы игровых сессий не найдены!"
        )

    sessions = []

    for file_path in files:

        session = load_session(file_path)

        sessions.append(session)

    # Объединяем таблицы в одну
    data = pd.concat(
        sessions, ignore_index=True
    )

    print("\nВсего загружено записей:", len(data))

    return data


# Проверка и фильтрация данных
def clean_data(data):

    data = data.copy()

    initial_count = len(data)

    # Преобразуем значения в числовой формат
    for column in COLUMNS:
        data[column] = pd.to_numeric(
            data[column], errors="coerce"
        )

    # Удаляем записи с пропусками
    data = data.dropna()

    # Оставляем нужную фазу и допустимые атаки
    data = data[
        (data["phase"] == 3) &
        (data["attack_id"].isin(ALLOWED_ATTACKS))
    ]

    # Проверяем корректность показателей
    data = data[
        (data["hp_before"].between(1, MAX_HP)) &
        (data["hp_lost"] >= 0) &
        (data["duration_ms"] > 0) &
        (data["damage_events"] >= 0) &
        (data["history_count"].between(0, 3)) &
        (data["hp_before"] - data["hp_after"]
         == data["hp_lost"]) &
        (data["kris_before"] + data["susie_before"]
         + data["ralsei_before"] == data["hp_before"]) &
        (data["kris_after"] + data["susie_after"]
         + data["ralsei_after"] == data["hp_after"])
    ]

    print("Корректных записей:", len(data))
    print("Исключено записей:", initial_count - len(data))

    return data.copy()


# Подготовка признаков
def prepare_features(data):

    data = data.copy()

    # Относительное здоровье перед атакой
    data["hp_ratio"] = data["hp_before"] / MAX_HP

    # Относительная потеря здоровья
    data["loss_ratio"] = (
        data["hp_lost"] / MAX_HP
    ).clip(0, 1)

    # Продолжительность атаки в секундах
    data["duration_sec"] = (
        data["duration_ms"] / 1000
    )

    return data


# Разделение на обучающую и тестовую выборки
def split_data(data):

    train = data[
        data["session_id"].isin(TRAIN_SESSIONS)
    ].copy()

    test = data[
        data["session_id"].isin(TEST_SESSIONS)
    ].copy()

    return train, test


# Сохранение подготовленных данных
def save_data(data, train, test):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Полная обработанная выборка
    data.to_csv(
        OUTPUT_DIR / "dataset.csv", index=False
    )

    # Обучающая выборка
    train.to_csv(
        OUTPUT_DIR / "train.csv", index=False
    )

    # Тестовая выборка
    test.to_csv(
        OUTPUT_DIR / "test.csv", index=False
    )

    print("\nОбучающих записей:", len(train))
    print("Тестовых записей:", len(test))

    print("\nФайлы сохранены в:", OUTPUT_DIR)


# Вывод информации о выборке
def show_statistics(data):

    print("\nРаспределение атак по сессиям:")

    print(pd.crosstab(
        data["session_id"],
        data["attack_id"]
    ))

    print("\nПодготовленные данные:")

    print(data[[
        "session_id",
        "trial_id",
        "attack_id",
        "hp_ratio",
        "previous_loss",
        "average_loss",
        "loss_ratio"
    ]].to_string(index=False))


# Основная функция подготовки данных
def prepare_data():

    data = load_data()

    data = clean_data(data)

    data = prepare_features(data)

    train, test = split_data(data)

    save_data(data, train, test)

    show_statistics(data)

if __name__ == "__main__":
    prepare_data()

