@echo off
echo Start app...
cd /d "%~dp0"

if not exist "..\\.venv\\Scripts\\activate.bat" (
    echo venv ne naiden. Creating...
    python -m venv ..\\.venv
    if errorlevel 1 (
        echo [Oshibka] Ne udalos sozdat venv. Ubedites chto Python ustanovlen.
        pause
        exit /b 1
    )
    echo venv sozdan.
)

call ..\\.venv\Scripts\activate.bat

echo Proverka zavisimostei...
pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
    echo Ne udalos ustanovit zavisimosti.
    pause
    exit /b 1
)

echo Zavisimosti ustanovleni. Zapusk...
python src\gui\app.py
pause
