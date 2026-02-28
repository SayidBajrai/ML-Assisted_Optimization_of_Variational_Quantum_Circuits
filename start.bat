@echo off
call .venv\Scripts\activate
start npx tailwindcss -i ./static/src/input.css -o ./static/css/main.css --watch
python app.py
pause
