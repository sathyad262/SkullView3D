# Launch SkullView 3D CQ500 Web Workstation (FastAPI + React/Three.js + CUDA Engine)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

Write-Host "Starting SkullView 3D FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$root\backend\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8000" `
    -PassThru

Write-Host "Starting SkullView 3D React/Three.js Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Green
$frontend = Start-Process -FilePath "npm.cmd" `
    -ArgumentList "--prefix", "frontend", "run", "dev" `
    -PassThru

Start-Sleep -Seconds 2
Start-Process "http://127.0.0.1:5173"
Write-Host "Both servers launched (Backend PID=$($backend.Id), Frontend PID=$($frontend.Id)). Close their windows to stop." -ForegroundColor Yellow
