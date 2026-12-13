"""Серверное приложение: обучение RandomForest на Wine и журнал обучения.

Эндпоинты:
    POST /api/train           — начальное обучение (один раз)
    POST /api/tune            — подбор гиперпараметров и сравнение с начальной
    GET  /api/training_logs   — чтение журнала обучения
"""

import pickle
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
from flask import Flask, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, train_test_split

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "wine.db"
MODEL_PATH = BASE_DIR / "model.pkl"

# Имена колонок: f1..f13 (должны совпадать с init_db.py)
FEATURE_NAMES = [f"f{i}" for i in range(1, 14)]

app = Flask(__name__)


# ===== Работа с базой данных =====

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def read_history():
    """Читает все записи из history. Возвращает (X, y)."""
    conn = get_db()
    cur = conn.cursor()
    cols = ", ".join(FEATURE_NAMES)
    cur.execute(f"SELECT {cols}, target FROM history")
    rows = cur.fetchall()
    conn.close()
    X = np.array([[r[name] for name in FEATURE_NAMES] for r in rows], dtype=float)
    y = np.array([r["target"] for r in rows], dtype=int)
    return X, y


def initial_model_exists():
    """Проверяет, есть ли уже запись с model_name='начальная' в training_logs."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT 1 FROM training_logs WHERE model_name = ? LIMIT 1",
        ("начальная",),
    )
    found = cur.fetchone() is not None
    conn.close()
    return found


def read_initial_accuracy():
    """Возвращает accuracy начальной модели (или None, если её нет)."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT accuracy FROM training_logs "
        "WHERE model_name = ? AND status = ? ORDER BY id DESC LIMIT 1",
        ("начальная", "success"),
    )
    row = cur.fetchone()
    conn.close()
    return row["accuracy"] if row else None


def insert_log(timestamp, model_name, status,
               accuracy=None, precision=None, recall=None, f1=None):
    """Вставляет одну строку в training_logs."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "INSERT INTO training_logs "
        "(timestamp, model_name, status, accuracy, precision, recall, f1) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (timestamp, model_name, status, accuracy, precision, recall, f1),
    )
    conn.commit()
    conn.close()


# ===== Работа с моделью =====

def load_model_payload():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def save_model_payload(payload):
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(payload, f)


def compute_metrics(y_true, y_pred):
    """Считает accuracy, precision, recall, f1 (макро-усреднение)."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


# ===== Эндпоинты =====

@app.route("/api/train", methods=["POST"])
def api_train():
    """Начальное обучение. Создаёт модель один раз."""
    # Шаг 1: защита от повторного вызова
    if initial_model_exists():
        return jsonify({
            "status": "error",
            "message": "Начальная модель уже существует. Эндпоинт /api/train вызывается один раз.",
        }), 409

    # Шаг 2: фиксация времени
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        # Шаг 3: чтение history
        X, y = read_history()
        if X.shape[0] < 10:
            raise RuntimeError("Недостаточно данных в history для обучения")

        # Шаг 4: подготовка массивов и разбиение
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        # Шаг 5: обучение с фиксированными гиперпараметрами
        model = RandomForestClassifier(n_estimators=10, max_depth=2, random_state=42)
        model.fit(X_train, y_train)

        # Шаг 6: оценка качества
        y_pred = model.predict(X_test)
        metrics = compute_metrics(y_test, y_pred)

        # Шаг 7: сохранение модели
        save_model_payload({"model": model, "name": "начальная"})

        # Шаг 8: запись в журнал
        insert_log(timestamp, "начальная", "success",
                   metrics["accuracy"], metrics["precision"],
                   metrics["recall"], metrics["f1"])

        # Шаг 9: ответ
        return jsonify({
            "status": "success",
            "model_name": "начальная",
            "train_size": int(X_train.shape[0]),
            "test_size": int(X_test.shape[0]),
            "metrics": metrics,
        })

    except Exception as e:
        # При ошибке шагов 3–7 пишем строку со status='error'
        try:
            insert_log(timestamp, "начальная", "error")
        except Exception:
            pass
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/tune", methods=["POST"])
def api_tune():
    """Подбор гиперпараметров. Сохраняет модель только если она лучше начальной."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    

    
    try:
        # Шаг 2: чтение history
        X, y = read_history()
        if X.shape[0] < 10:
            raise RuntimeError("Недостаточно данных в history для обучения")

        # Шаг 3: подготовка и разбиение (та же test-выборка, что в /api/train)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, stratify=y
        )

        # Шаг 4: подбор гиперпараметров
        param_grid = {
            "n_estimators": [50, 100, 200],
            "max_depth": [None, 5, 10],
            "min_samples_leaf": [1, 2, 4],
        }
        base = RandomForestClassifier(random_state=42)
        grid = GridSearchCV(
            base, param_grid, cv=5,
            scoring="accuracy", n_jobs=-1,
        )
        grid.fit(X_train, y_train)
        best_model = grid.best_estimator_

        # Шаг 5: оценка лучшей модели на тесте
        y_pred = best_model.predict(X_test)
        best_metrics = compute_metrics(y_test, y_pred)

        # Шаг 6: сравнение с начальной моделью по accuracy
        initial_accuracy = read_initial_accuracy()
        if initial_accuracy is None:
            raise RuntimeError("Начальная модель не найдена. Сначала вызовите POST /api/train.")

        improved = best_metrics["accuracy"] > initial_accuracy

        # Шаг 7: сохранение модели только при улучшении
        if improved:
            save_model_payload({"model": best_model, "name": "лучшая"})

        # Шаг 8: запись в журнал (success / worse)
        status = "success" if improved else "worse"
        insert_log(timestamp, "лучшая", status,
                   best_metrics["accuracy"], best_metrics["precision"],
                   best_metrics["recall"], best_metrics["f1"])

        # Шаг 9: ответ
        return jsonify({
            "status": status,
            "model_name": "лучшая",
            "best_params": grid.best_params_,
            "best_metrics": best_metrics,
            "initial_metrics": {"accuracy": initial_accuracy},
            "improved": improved,
        })

    except Exception as e:
        try:
            insert_log(timestamp, "лучшая", "error")
        except Exception:
            pass
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/api/training_logs", methods=["GET"])
def api_training_logs():
    """Возвращает последние 20 записей журнала обучения."""
    conn = get_db()
    cur = conn.cursor()
    cur.execute(
        "SELECT id, timestamp, model_name, status, accuracy, precision, recall, f1 "
        "FROM training_logs ORDER BY id DESC LIMIT 20"
    )
    rows = [dict(r) for r in cur.fetchall()]
    conn.close()
    return jsonify(rows)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)