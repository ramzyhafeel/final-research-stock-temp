# start_news_collector.ps1 - Start background news collector service
Write-Host "Starting Sri Lankan News Collector Service..." -ForegroundColor Cyan
& .\.venv\Scripts\python.exe -m src.news.news_scheduler
