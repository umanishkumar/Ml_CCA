@echo off
cd /d "%~dp0"
if not exist venv python -m venv venv
if errorlevel 1 goto fail
call venv\Scripts\activate.bat
pip install -r requirements.txt
if errorlevel 1 goto fail
if not exist outputs\tables\results.json python run_all.py
python app.py
pause
exit /b 0
:fail
echo Setup failed. Check that Python is installed and you are online.
pause
