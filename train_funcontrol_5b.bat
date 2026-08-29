@echo off
chcp 65001 >nul
REM =============================================================================
REM  Wan2.2-Fun-5B-Control -> VIDEO REFINER (degraded -> clean, paired)  H200
REM  Thin wrapper: ALL logic/preflight/launch is in run_funcontrol_train.py
REM  (cmd if-blocks and inline JSON kept breaking, so they are gone).
REM
REM  Edit only the two things below: TRAIN_MODE and NUM_FRAMES.
REM    TRAIN_MODE=lora  -> LoRA rank128, lr 1e-4 (safe, no forgetting)
REM    TRAIN_MODE=full  -> full DiT, lr 1e-5 (max quality, needs data)
REM  Dataset: data/refiner_control  (video/ + control_video/ + metadata.csv)
REM  metadata.csv columns MUST be: video,control_video,prompt (option 4).
REM
REM  OOM fallbacks: append  --gc_offload   or (full only) --adam8bit
REM  Quick sanity:  run_smoke_funcontrol_5b.bat  (1 pair / 17 frames / 1 step)
REM =============================================================================
set PYTHONUNBUFFERED=1
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1

set TRAIN_MODE=lora
set NUM_FRAMES=41

call G:\Lora\DiffSynth-Studio\0000\DiffSynth-Studio\deef2\Scripts\activate.bat
if errorlevel 1 goto :fail
cd /d G:\Lora\DiffSynth-Studio\0000\DiffSynth-Studio

python run_funcontrol_train.py --mode %TRAIN_MODE% --num_frames %NUM_FRAMES%
if errorlevel 1 goto :fail

echo.
echo ==== Training finished OK ====
pause
exit /b 0

:fail
echo.
echo ==== Training FAILED (see messages above) ====
pause
exit /b 1
