@echo off
python -m venv .venv
call .venv\Scripts\activate
pip install flask qiskit qiskit-aer qiskit-algorithms numpy torch scipy matplotlib pyinstaller
npm install -D tailwindcss
npx tailwindcss init
echo Setup Complete.
pause
