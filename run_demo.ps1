$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    throw "Project environment not found. Run: python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements-lock.txt"
}
$env:BIOMARKER_OFFLINE = "1"
& $Python -m streamlit run app.py --server.headless true --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
