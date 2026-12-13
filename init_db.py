"""Инициализация базы данных wine.db.

Создаёт таблицы history и training_logs, заполняет history датасетом Wine.
Обучение модели здесь НЕ выполняется — начальная модель создаётся
первым вызовом POST /api/train.
"""

import sqlite3
from pathlib import Path

from sklearn.datasets import load_wine

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "wine.db"

# Имена колонок: f1..f13 (короткие, без спецсимволов).
# Соответствие исходным именам признаков Wine:
#   f1=alcohol, f2=malic_acid, ..., f13=proline
FEATURE_NAMES = [f"f{i}" for i in range(1, 14)]


def init_db():
    """Создаёт таблицы и заполняет history данными Wine."""
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    # Удаляем старые таблицы, чтобы скрипт можно было перезапускать
    cur.execute("DROP TABLE IF EXISTS history")
    cur.execute("DROP TABLE IF EXISTS training_logs")

    # Таблица history: id, 13 признаков (f1..f13), метка класса.
    # Поля timestamp НЕТ.
    feature_cols = ", ".join(f"{name} REAL NOT NULL" for name in FEATURE_NAMES)
    cur.execute(f"""
        CREATE TABLE history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            {feature_cols},
            target INTEGER NOT NULL
        )
    """)

    # Таблица training_logs: журнал обучения
    cur.execute("""
        CREATE TABLE training_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            model_name TEXT NOT NULL,
            status TEXT NOT NULL,
            accuracy REAL,
            precision REAL,
            recall REAL,
            f1 REAL
        )
    """)

    # Загружаем датасет Wine и пишем все 178 строк в history
    data = load_wine()
    X, y = data.data, data.target

    placeholders = ", ".join(["?"] * (len(FEATURE_NAMES) + 1))
    rows = [tuple(map(float, x)) + (int(t),) for x, t in zip(X, y)]
    cur.executemany(
        f"INSERT INTO history ({', '.join(FEATURE_NAMES)}, target) "
        f"VALUES ({placeholders})",
        rows,
    )
    conn.commit()

    cur.execute("SELECT COUNT(*) FROM history")
    count = cur.fetchone()[0]
    conn.close()
    print(f"[init_db] history: {count} rows, training_logs created.")
    print("[init_db] Done. Run app.py and call POST /api/train.")


if __name__ == "__main__":
    init_db()