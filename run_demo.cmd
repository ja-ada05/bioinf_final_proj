@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Project environment not found.
    echo Create it with: python -m venv .venv
    echo Then run: .venv\Scripts\python.exe -m pip install -r requirements-lock.txt
    pause
    exit /b 1
)

rem Research demo: default to the pre-downloaded, local cache only.
set "BIOMARKER_OFFLINE=1"
".venv\Scripts\python.exe" -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
endlocal
