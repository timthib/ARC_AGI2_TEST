@echo off
REM ARC-AGI Environment Setup Script for Windows
REM This script creates a Python virtual environment and installs dependencies

echo ==========================================
echo ARC-AGI Environment Setup (Windows)
echo ==========================================
echo.

REM Check for Python
python --version >nul 2>&1
if errorlevel 1 (
    echo Error: Python not found. Please install Python 3.9 or higher (3.12 recommended).
    echo Download Python 3.12 from: https://www.python.org/downloads/
    pause
    exit /b 1
)

echo Detected Python:
python --version
echo.

REM Check Python version
for /f "tokens=2 delims=. " %%a in ('python --version 2^>^&1') do set PYTHON_MAJOR=%%a
for /f "tokens=3 delims=. " %%a in ('python --version 2^>^&1') do set PYTHON_MINOR=%%a
if %PYTHON_MAJOR% LSS 3 (
    echo Error: Python 3.9 or higher is required (3.12 recommended).
    pause
    exit /b 1
)
if %PYTHON_MAJOR% EQU 3 (
    if %PYTHON_MINOR% LSS 9 (
        echo Error: Python 3.9 or higher is required (3.12 recommended).
        pause
        exit /b 1
    )
    if %PYTHON_MINOR% LSS 12 (
        echo Note: Python 3.12 is recommended for best compatibility and performance
    )
)

REM Create virtual environment
if exist venv (
    echo Virtual environment already exists.
    set /p RECREATE="Do you want to recreate it? (y/N): "
    if /i "%RECREATE%"=="y" (
        echo Removing old environment...
        rmdir /s /q venv
    ) else (
        echo Using existing environment.
        goto :activate
    )
)

echo Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo Error: Failed to create virtual environment.
    pause
    exit /b 1
)

:activate
echo Activating virtual environment...
call venv\Scripts\activate.bat
if errorlevel 1 (
    echo Error: Failed to activate virtual environment.
    pause
    exit /b 1
)

echo Upgrading pip, setuptools, and wheel...
python -m pip install --upgrade pip setuptools wheel --quiet

echo Installing dependencies from requirements.txt...
pip install -r requirements.txt
if errorlevel 1 (
    echo Error: Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo ==========================================
echo Setup Complete!
echo ==========================================
echo.
echo Next steps:
echo.
echo 1. Activate the virtual environment:
echo    venv\Scripts\activate
echo.
echo 2. Run a quick test:
echo    python quick_test.py
echo.
echo 3. Run training scripts:
echo    python train_script.py
echo    python train_12x12.py
echo.
echo To deactivate the environment later:
echo    deactivate
echo.
pause

