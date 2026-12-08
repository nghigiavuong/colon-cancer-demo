@echo off
setlocal
cd /d "%~dp0"
set "COLON_DEMO_PYTHON=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%COLON_DEMO_PYTHON%" set "COLON_DEMO_PYTHON=python"
echo Starting Colon AI demo at http://localhost:8501
"%COLON_DEMO_PYTHON%" -m streamlit run "%~dp0app.py" --server.address 127.0.0.1 --server.port 8501 --server.maxUploadSize 512
pause
