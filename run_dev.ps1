# run_dev.ps1 - Launch Dev Servers (FastAPI Backend + Vite Frontend)
Write-Host "Starting FastAPI Backend on http://127.0.0.1:8000..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot'; .\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload"

Start-Sleep -Seconds 2

Write-Host "Starting Vite React Dev Server on http://127.0.0.1:5173..." -ForegroundColor Cyan
Start-Process powershell -ArgumentList "-NoExit", "-Command", "cd '$PSScriptRoot\frontend'; npm run dev -- --host 127.0.0.1 --port 5173"

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173"

Write-Host "Development environment started! Both servers running." -ForegroundColor Green
