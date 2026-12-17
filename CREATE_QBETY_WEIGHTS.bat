@echo off
setlocal
cd /d "%~dp0"
title Qbety - Create initial checkpoint
if not exist ".venv\Scripts\python.exe" (
  echo Run SETUP_QBETY.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" init_qbety_500m.py
if errorlevel 1 (
  echo Checkpoint creation failed. The 500M model needs several GB of free RAM.
  pause
  exit /b 1
)
echo Checkpoint created with random weights. It is NOT a trained chatbot.
pause
