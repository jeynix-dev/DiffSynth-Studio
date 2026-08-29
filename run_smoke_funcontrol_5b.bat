@echo off
chcp 65001 >nul
REM  Sanity run: 1 pair / 17 frames / 1 step. Proves the whole pipeline works.
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set TRAIN_MODE=lora

call G:\Lora\DiffSynth-Studio\0000\DiffSynth-Studio\deef2\Scripts\activate.bat
if errorlevel 1 goto :fail
cd /d G:\Lora\DiffSynth-Studio\0000\DiffSynth-Studio

python run_funcontrol_train.py --mode %TRAIN_MODE% --smoke
if errorlevel 1 goto :fail

echo.
echo ==== SMOKE OK ====
pause
exit /b 0

:fail
echo.
echo ==== SMOKE FAILED (see messages above) ====
pause
exit /b 1
