@echo off
cd /d "%~dp0"
if exist .deps\streamlit\__init__.py set "PYTHONPATH=%CD%\.deps;%PYTHONPATH%"
set OMP_NUM_THREADS=2
python -m streamlit run app.py --global.developmentMode false --browser.gatherUsageStats false
pause
