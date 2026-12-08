# train_models.ps1 - Run ML training pipeline
Write-Host "Running Machine Learning Training & Evaluation Pipeline..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe pipeline.py --step train
