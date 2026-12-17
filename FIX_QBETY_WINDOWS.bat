@echo off
setlocal
cd /d "%~dp0"
title Qbety - Repair environment and launch

echo ============================================
echo       Qbety by Be6aCompany
echo       Windows environment repair
echo ============================================
echo.

if not exist "chat_qbety.py" (
  echo ERROR: chat_qbety.py is missing from this folder.
  echo Download the latest project ZIP from:
  echo https://github.com/Be6a/my-ai/archive/refs/heads/main.zip
  echo Extract it to a new folder, copy your checkpoint into checkpoints, then run this BAT again.
  pause
  exit /b 2
)
if not exist "model_500m.py" (
  echo ERROR: model_500m.py is missing. Download the latest project ZIP.
  pause
  exit /b 2
)
where py >nul 2>nul
if errorlevel 1 (
  echo ERROR: Python launcher was not found. Install Python 3.12 from python.org.
  pause
  exit /b 2
)

echo Removing only the broken virtual environment. Your model files are NOT deleted.
if exist ".venv" rmdir /s /q ".venv"
if errorlevel 1 goto failed

py -3.12 -m venv .venv
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install --upgrade pip setuptools wheel
if errorlevel 1 goto failed

".venv\Scripts\python.exe" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed

if not exist "checkpoints\qbety_500m.pt" (
  echo.
  echo Python environment is repaired, but model checkpoint is missing.
  echo Create the folder checkpoints and copy qbety_500m.pt into it.
  echo Expected path: %CD%\checkpoints\qbety_500m.pt
  pause
  exit /b 3
)

echo.
echo Starting Qbety. The model must have been trained to produce meaningful answers.
".venv\Scripts\python.exe" chat_qbety.py --model "checkpoints\qbety_500m.pt"
pause
exit /b 0

:failed
echo.
echo Repair failed. Copy the full text in this window and send it.
pause
exit /b 1
