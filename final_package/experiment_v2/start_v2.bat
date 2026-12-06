@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate error-cascades
python -u experiment_v2\run_v2.py --workers 6 --budget 6 %* >> experiment_v2\run_v2_console.log 2>&1
