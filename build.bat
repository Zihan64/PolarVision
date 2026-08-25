@echo off
rem ============================================================
rem  PolarVision - Windows Build Script
rem  Pure ASCII. No chcp tricks. Works on any Windows 10/11.
rem ============================================================

echo.
echo ============================================================
echo   PolarVision - Windows Build Script
echo ============================================================
echo.

rem ---- Step 0: Check Python ----
echo [0/4] Checking Python installation...
where python >nul 2>nul
if errorlevel 1 (
    echo.
    echo ERROR: Python is not installed or not on PATH.
    echo.
    echo Please:
    echo   1. Download Python 3.10/3.11/3.12 from python.org
    echo   2. During install, check "Add Python to PATH"
    echo   3. Restart this computer, then run build.bat again
    echo.
    pause
    exit /b 1
)
python --version
echo Python found.
echo.

rem ---- Step 1: Virtual environment ----
echo [1/4] Creating virtual environment...
if exist venv\Scripts\python.exe (
    echo venv already exists, reusing it.
) else (
    python -m venv venv
    if errorlevel 1 (
        echo.
        echo ERROR: Failed to create venv.
        echo Possible causes:
        echo   - Folder path contains non-ASCII characters or spaces.
        echo     Move the project to C:\Projects\polarvision and retry.
        echo   - Python venv module is missing; reinstall Python.
        echo.
        pause
        exit /b 1
    )
)
echo.

rem ---- Step 2: Install dependencies ----
echo [2/4] Installing dependencies (this may take 3-8 minutes)...
echo.
call venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto error_pip

call venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error_pip

rem pygrabber is optional; gives friendly camera names on Windows
call venv\Scripts\python.exe -m pip install pygrabber
echo.

rem ---- Step 3: Self-test ----
echo [3/4] Running pipeline self-test...
call venv\Scripts\python.exe -m polarvision.synthetic
if errorlevel 1 goto error_test
call venv\Scripts\python.exe -m polarvision.cli sample_images\intact.png --out _test_reports
if errorlevel 1 goto error_test
echo.

rem ---- Step 4: Package with PyInstaller ----
echo [4/4] Building exe with PyInstaller (2-5 minutes)...
echo.
call venv\Scripts\pyinstaller.exe build.spec --clean --noconfirm
if errorlevel 1 goto error_pyi
echo.

echo ============================================================
echo   BUILD COMPLETE
echo ============================================================
echo.
echo   EXE location:
echo     dist\PolarVision\PolarVision.exe
echo.
echo   To use:
echo     1. Plug in a USB webcam (recommended).
echo     2. Double-click PolarVision.exe.
echo     3. Click START on the welcome screen.
echo     4. The app auto-detects all cameras and prefers
echo        external USB ones. You can also pick from the
echo        Camera dropdown on the right panel.
echo.
echo   To deploy on another Windows PC:
echo     Copy the entire dist\PolarVision\ folder.
echo     No Python install needed on target PC.
echo ============================================================
echo.
pause
exit /b 0


:error_pip
echo.
echo ============================================================
echo   ERROR: pip install failed.
echo   Possible causes:
echo     - Slow or blocked network.
echo       Try a Chinese mirror, then re-run build.bat:
echo.
echo       venv\Scripts\python.exe -m pip config set global.index-url ^
https://pypi.tuna.tsinghua.edu.cn/simple
echo.
echo     - Antivirus blocking downloads.
echo ============================================================
pause
exit /b 1

:error_test
echo.
echo ============================================================
echo   ERROR: Pipeline self-test failed.
echo   Check the messages above this line for details.
echo ============================================================
pause
exit /b 1

:error_pyi
echo.
echo ============================================================
echo   ERROR: PyInstaller failed.
echo   Possible causes:
echo     - Antivirus blocking. Whitelist this folder.
echo     - Insufficient disk space (need about 2 GB free).
echo ============================================================
pause
exit /b 1
