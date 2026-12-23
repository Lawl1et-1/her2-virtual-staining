@echo off
rem Starts the HER2 virtual staining demo on this PC and opens it in the browser.
rem Double-click this file, or run it from a terminal. Close the window to stop the demo.
rem Research prototype, not a diagnostic tool.

cd /d "%~dp0"
if "%DEMO_PORT%"=="" set DEMO_PORT=8501

if not exist ".venv\Scripts\python.exe" (
    echo [demo] .venv not found. Create it first: python -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt -e .
    pause
    exit /b 1
)
if not exist "results\precomputed\asp256" (
    echo [demo] results\precomputed\asp256 is missing. The demo needs the precomputed ASP outputs on this PC.
    pause
    exit /b 1
)
if not exist "checkpoints\her2_classifier\best.pt" (
    echo [demo] checkpoints\her2_classifier\best.pt is missing. The HER2 score will not be shown.
)

netstat -ano | findstr /r /c:":%DEMO_PORT% .*LISTENING" >nul
if not errorlevel 1 (
    echo [demo] Something is already serving port %DEMO_PORT%, most likely the demo. Opening it in the browser.
    start "" http://localhost:%DEMO_PORT%
    timeout /t 5 >nul
    exit /b 0
)

echo [demo] Starting at http://localhost:%DEMO_PORT% (the browser opens when the app is ready; a first start can take about a minute) ...
rem headless: a non-headless first run waits for an e-mail prompt on stdin and never serves
rem open the browser only once the server answers: a first start is much slower than a warm one
if not "%DEMO_NO_BROWSER%"=="1" start "" /b powershell -NoProfile -Command "for($i=0;$i -lt 180;$i++){try{if((Invoke-WebRequest 'http://localhost:%DEMO_PORT%/_stcore/health' -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200){Start-Process 'http://localhost:%DEMO_PORT%';break}}catch{};Start-Sleep 1}"
".venv\Scripts\python.exe" -m streamlit run app\app.py --server.port %DEMO_PORT% --server.headless true --browser.gatherUsageStats false
pause
