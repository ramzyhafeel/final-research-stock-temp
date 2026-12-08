# run_react.ps1 - Launch CSE NewsPredict Full-Stack System (React UI + FastAPI)
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host "  CSE NewsPredict - Political News Stock Prediction System       " -ForegroundColor Yellow
Write-Host "  Serving Vite React UI + FastAPI REST Backend                   " -ForegroundColor Cyan
Write-Host "=================================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Opening Application at: http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop." -ForegroundColor Gray
Write-Host ""

Start-Process "http://127.0.0.1:8000"

& .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
