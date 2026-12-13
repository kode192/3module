# Обучение классификационной модели с журналом обучения (образец)

Серверное приложение на Flask: обучение RandomForest на датасете Wine,
подбор гиперпараметров и ведение журнала обучения в SQLite.

## Состав проекта

- `app.py` — сервер и эндпоинты.
- `init_db.py` — создание базы данных и заполнение history.
- `client_demo.py` — клиентский скрипт для демонстрации.
- `requirements.txt` — зависимости.
- `run.txt` — содержимое для создания `run.bat` (запуск сервера).
- `demo.txt` — содержимое для создания `demo.bat` (запуск клиента).
- `.gitignore` — исключения для Git.

## Установка и запуск

1. Создать виртуальное окружение и активировать его:
   ```
   python -m venv venv
   venv\Scripts\activate
   ```
2. Установить зависимости:
   ```
   pip install -r requirements.txt
   ```
3. Создать файл `run.bat` и скопировать в него содержимое `run.txt`:
   ```bat
   @echo off
   call venv\Scripts\activate
   if not exist wine.db (
       echo Database not found. Creating...
       python init_db.py
   )
   python app.py
   pause
   ```
4. Запустить сервер:
   ```
   .\run.bat
   ```
   При первом запуске `run.bat` сам создаст базу данных (вызовет `init_db.py`),
   затем запустит сервер. При повторных запусках база данных не пересоздаётся.
   Альтернатива — запустить вручную:
   ```
   python init_db.py
   python app.py
   ```
5. Создать файл `demo.bat` и скопировать в него содержимое `demo.txt`:
   ```bat
   @echo off
   call venv\Scripts\activate
   python client_demo.py
   pause
   ```
6. Запустить демонстрацию в отдельном терминале.

   В VS Code откройте панель терминала (`Ctrl + ~`) и разделите её на две
   панели: значок «Split Terminal» в правом верхнем углу панели терминала
   (или `Ctrl + Shift + 5`).

   - В левой панели запустите сервер:
     ```
     .\run.bat
     ```
   - В правой панели запустите клиент:
     ```
     .\demo.bat
     ```

   Клиент последовательно отправит запросы `POST /api/train`,
   `POST /api/tune`, `GET /api/training_logs` и выведет ответы в формате JSON.
   Оба терминала видны одновременно — это удобно для проверки и скриншота.

## Эндпоинты

- `POST /api/train` — начальное обучение (один раз).
- `POST /api/tune` — подбор гиперпараметров.
- `GET /api/training_logs` — журнал обучения.

## Пример запроса через curl

```
curl -X POST http://127.0.0.1:5000/api/train
curl -X POST http://127.0.0.1:5000/api/tune
curl http://127.0.0.1:5000/api/training_logs
```

## Работа с Git

1. Инициализировать локальный репозиторий в папке проекта:
   ```
   git init
   ```
2. Добавить файлы в индекс и выполнить первый коммит:
   ```
   git add .
   git commit -m "Первая версия проекта"
   ```
3. Создать пустой репозиторий на GitHub (без README и .gitignore).
4. Связать локальный репозиторий с удалённым (подставьте свой URL):
   ```
   git remote add origin https://github.com/ВАШ_ЛОГИН/ИМЯ_РЕПОЗИТОРИЯ.git
   ```
5. Отправить изменения:
   ```
   git push -u origin main
   ```
   Если ветка называется `master`, замените `main` на `master`.

В репозиторий не помещаются: виртуальное окружение (`venv/`), база данных
(`wine.db`), файл модели (`model.pkl`), кэш Python (`__pycache__/`) — они
перечислены в `.gitignore`.

## Возможные проблемы

### Ошибка активации venv в PowerShell

Если терминал VS Code по умолчанию — PowerShell и при выполнении
`venv\Scripts\activate` появляется ошибка вида
«File ...\Activate.ps1 cannot be loaded because running scripts is disabled»,
это связано с политикой выполнения скриптов PowerShell.

Решение: переключить терминал VS Code на Command Prompt (cmd).

1. Нажмите `Ctrl + Shift + P`.
2. Введите `Terminal: Select Default Profile` и выберите этот пункт.
3. В списке выберите `Command Prompt`.
4. Закройте текущий терминал и откройте новый (`Ctrl + ~`).

После этого `venv\Scripts\activate` и `.\run.bat` работают без ошибок:
в cmd политика выполнения скриптов не проверяется.