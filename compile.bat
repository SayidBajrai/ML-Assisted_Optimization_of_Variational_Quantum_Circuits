@echo off
call .venv\Scripts\activate
pyinstaller --noconfirm --onefile --windowed --add-data "templates;templates" --add-data "static;static" app.py
echo Build Complete. Check the dist folder.
pause
