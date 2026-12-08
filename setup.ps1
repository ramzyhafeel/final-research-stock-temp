# setup.ps1 - Environment setup script for CSE NewsPredict
Write-Host "Setting up CSE NewsPredict Environment..." -ForegroundColor Cyan

if (-not (Test-Path .venv)) {
    Write-Host "Creating Python virtual environment (.venv)..."
    python -m venv .venv
}

Write-Host "Upgrading pip and installing requirements..."
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Setup completed successfully!" -ForegroundColor Green
