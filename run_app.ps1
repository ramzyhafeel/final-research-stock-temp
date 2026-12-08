# run_app.ps1 - Launch CSE NewsPredict (Default: React Full-Stack UI)
param (
    [string]$Mode = "react" # "react" or "streamlit"
)

if ($Mode -eq "streamlit") {
    Write-Host "Starting CSE NewsPredict Streamlit Prototype on http://127.0.0.1:8501..." -ForegroundColor Cyan
    Start-Process "http://127.0.0.1:8501"
    & .\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
} else {
    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host "  CSE NewsPredict - Political News Stock Prediction System       " -ForegroundColor Yellow
    Write-Host "  Full-Stack React Dashboard + FastAPI Backend                   " -ForegroundColor Cyan
    Write-Host "=================================================================" -ForegroundColor Cyan
    Write-Host ""
    Write-Host "Opening Application at: http://127.0.0.1:8000" -ForegroundColor Green
    Write-Host "Press Ctrl+C to terminate." -ForegroundColor Gray
    Write-Host ""
    
    Start-Process "http://127.0.0.1:8000"
    & .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
}
