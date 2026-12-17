@echo off
setlocal
cd /d "%~dp0"
title MY AI 150M - XEON CPU TEST

echo.
echo ============================================
echo       MY AI 150M - XEON CPU TEST
echo ============================================
echo.
echo This runs a one-step technical test only.
echo It does NOT train a useful chat model.
echo.

where py >nul 2>nul
if errorlevel 1 goto no_python

py -3.12 --version >nul 2>nul
if errorlevel 1 (
  set "PY_CMD=py -3"
) else (
  set "PY_CMD=py -3.12"
)

if not exist ".venv\Scripts\python.exe" (
  %PY_CMD% -m venv .venv
  if errorlevel 1 goto failed
)

set "VPY=%CD%\.venv\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip
if errorlevel 1 goto failed
"%VPY%" -m pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cpu
if errorlevel 1 goto failed

if not exist "model_150m.py" goto missing_files
if not exist "train_150m.py" goto missing_files
if not exist "data_demo.txt" goto missing_data

echo Checking architecture...
"%VPY%" -c "from model_150m import GPTConfig,MYAI150M,count_parameters; m=MYAI150M(GPTConfig()); print('Full model parameters:',format(count_parameters(m),',')); print('Expected: 149,436,672')"
if errorlevel 1 goto failed

echo Running one reduced-context CPU smoke-test step...
"%VPY%" train_150m.py --data data_demo.txt --out checkpoints\xeon_smoke_test.pt --steps 1 --batch-size 1 --grad-accum 1 --block-size 64 --eval-every 1 --eval-iters 1 --allow-cpu
if errorlevel 1 goto failed

echo.
echo SUCCESS: CPU smoke test completed.
echo This is NOT a trained conversational model.
pause
exit /b 0

:no_python
echo Python was not found. Install Python 3.12 from python.org.
pause
exit /b 1

:missing_files
echo Required source files are missing. Extract the entire ZIP.
pause
exit /b 1

:missing_data
echo data_demo.txt is missing. Extract the entire ZIP.
pause
exit /b 1

:failed
echo.
echo The test stopped because of an error. Copy this window's text.
pause
exit /b 1
