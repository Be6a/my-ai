@echo off
setlocal
cd /d "%~dp0"
title Qbety - Setup

echo ============================================
echo          Qbety by Be6aCompany
echo ============================================
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher was not found. Install Python 3.12 from python.org.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" py -3.12 -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed
echo.
echo Setup completed.
echo To create random 500M weights, run CREATE_QBETY_WEIGHTS.bat.
echo Random weights are NOT trained and cannot chat meaningfully.
pause
exit /b 0
:failed
echo Setup failed. Copy the error text and send it for troubleshooting.
pause
exit /b 1
