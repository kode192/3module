@echo off
call venv\Scripts\activate
if not exist wine.db (
    echo Database not found. Creating...
    python init_db.py
)
python app.py
pause