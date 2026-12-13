"""Клиентский скрипт: демонстрация работы эндпоинтов.

Запустите сервер (app.py), затем выполните этот скрипт:
    python client_demo.py
"""

import json

import requests

BASE_URL = "http://127.0.0.1:5000"


def pretty(obj):
    """Красивый вывод JSON."""
    return json.dumps(obj, ensure_ascii=False, indent=2)


def main():
    # 1) Начальное обучение
    print("=" * 60)
    print("POST /api/train")
    print("=" * 60)
    try:
        r = requests.post(f"{BASE_URL}/api/train")
    except requests.ConnectionError:
        print("Сервер не запущен. Сначала запустите app.py.")
        return
    print(f"HTTP {r.status_code}")
    print(pretty(r.json()))

    # 2) Подбор гиперпараметров
    print()
    print("=" * 60)
    print("POST /api/tune")
    print("=" * 60)
    r = requests.post(f"{BASE_URL}/api/tune")
    print(f"HTTP {r.status_code}")
    print(pretty(r.json()))

    # 3) Чтение журнала
    print()
    print("=" * 60)
    print("GET /api/training_logs")
    print("=" * 60)
    r = requests.get(f"{BASE_URL}/api/training_logs")
    print(f"HTTP {r.status_code}")
    print(pretty(r.json()))


if __name__ == "__main__":
    main()