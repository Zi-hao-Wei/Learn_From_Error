@echo off
chcp 65001 >nul
cd /d "%~dp0.."
call "%USERPROFILE%\miniconda3\condabin\conda.bat" activate error-cascades
python -u experiment_v2\ood_hotpotqa.py --parquet "%~dp0..\..\ood_data\hotpot_distractor_validation.parquet" --workers 6 >> experiment_v2\ood_console.log 2>&1
