# ============================================================
#  PolarVision - Windows Build Script (PowerShell version)
# ============================================================
#  Use this if build.bat has issues. Run by right-clicking
#  this file -> "Run with PowerShell", OR open PowerShell
#  in this folder and run:
#      .\build.ps1
#  If you see an execution policy error, run this first:
#      Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
# ============================================================

$ErrorActionPreference = "Stop"

function Write-Header($text) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "  $text" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""
}

function Fail($text) {
    Write-Host ""
    Write-Host "============================================================" -ForegroundColor Red
    Write-Host "  ERROR: $text" -ForegroundColor Red
    Write-Host "============================================================" -ForegroundColor Red
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Header "PolarVision - Windows Build Script"

# Step 0: Check Python
Write-Host "[0/4] Checking Python installation..."
try {
    $pyver = & python --version 2>&1
    Write-Host "Found: $pyver"
} catch {
    Fail @"
Python not found.
  1. Install Python 3.10/3.11/3.12 from https://www.python.org/downloads/
  2. Tick "Add Python to PATH" during install
  3. Restart this computer, then run build.ps1 again
"@
}

# Step 1: Virtual env
Write-Host ""
Write-Host "[1/4] Creating virtual environment..."
if (Test-Path "venv\Scripts\python.exe") {
    Write-Host "venv already exists, reusing it."
} else {
    & python -m venv venv
    if (-not (Test-Path "venv\Scripts\python.exe")) {
        Fail "Failed to create venv. Try moving the folder to C:\Projects\polarvision"
    }
}

$venvPy = "venv\Scripts\python.exe"

# Step 2: Install dependencies
Write-Host ""
Write-Host "[2/4] Installing dependencies (3-8 minutes)..."
& $venvPy -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { Fail "pip upgrade failed (network issue?)" }

& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { Fail "pip install failed. Try a mirror: $venvPy -m pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple" }

& $venvPy -m pip install pygrabber

# Step 3: Self-test
Write-Host ""
Write-Host "[3/4] Running pipeline self-test..."
& $venvPy -m polarvision.synthetic
if ($LASTEXITCODE -ne 0) { Fail "Synthetic image generation failed." }
& $venvPy -m polarvision.cli sample_images\intact.png --out _test_reports
if ($LASTEXITCODE -ne 0) { Fail "Self-test pipeline failed." }

# Step 4: PyInstaller
Write-Host ""
Write-Host "[4/4] Building exe with PyInstaller (2-5 minutes)..."
& "venv\Scripts\pyinstaller.exe" build.spec --clean --noconfirm
if ($LASTEXITCODE -ne 0) { Fail "PyInstaller failed. Whitelist this folder in your antivirus and retry." }

Write-Header "BUILD COMPLETE"
Write-Host "  EXE: dist\PolarVision\PolarVision.exe"
Write-Host ""
Write-Host "  Usage:"
Write-Host "    1. Plug in a USB webcam (recommended)"
Write-Host "    2. Double-click PolarVision.exe"
Write-Host "    3. Click START on the welcome screen"
Write-Host "    4. App auto-detects cameras; pick from dropdown if needed"
Write-Host ""
Read-Host "Press Enter to exit"
