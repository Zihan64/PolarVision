@echo off
rem ============================================================
rem  PolarVision - DEV mode (no exe build, just run Python)
rem  Useful for quickly testing the app before doing a full build.
rem ============================================================

echo.
echo ============================================================
echo   PolarVision - Development Run
echo ============================================================
echo.

where python >nul 2>nul
if errorlevel 1 (
    echo ERROR: Python not found. Install Python 3.10/3.11/3.12 first.
    pause
    exit /b 1
)

if not exist venv\Scripts\python.exe (
    echo [setup] Creating venv for the first time...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: venv creation failed. Move project to a path without
        echo        Chinese characters or spaces, then try again.
        pause
        exit /b 1
    )
    call venv\Scripts\python.exe -m pip install --upgrade pip
    call venv\Scripts\python.exe -m pip install -r requirements.txt
    call venv\Scripts\python.exe -m pip install pygrabber
)

echo Launching PolarVision...
call venv\Scripts\python.exe main.py

pause
