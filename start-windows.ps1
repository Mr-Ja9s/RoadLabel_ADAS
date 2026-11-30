# RoadLabel ADAS — Windows PowerShell Launcher (VS Code Terminal)
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvUvicorn = Join-Path $Root "backend\.venv\Scripts\uvicorn.exe"
$VenvCelery = Join-Path $Root "backend\.venv\Scripts\celery.exe"

if (-not (Test-Path $VenvUvicorn)) {
    Write-Host "Python virtual environment not found at backend\.venv." -ForegroundColor Yellow
    Write-Host "Follow backend\README_WINDOWS.md to install PyTorch CUDA + backend\requirements.txt first." -ForegroundColor Yellow
    exit 1
}

Write-Host "Starting FastAPI AI Backend (RF-DETR Nano / ONNX / SAM 2) on http://127.0.0.1:8001 ..." -ForegroundColor Cyan
$FastApiProc = Start-Process -FilePath $VenvUvicorn `
    -ArgumentList "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8001" `
    -WorkingDirectory $Root `
    -PassThru

# Optional: launch Celery worker automatically if local Redis/Valkey is listening on 127.0.0.1:6379
$RedisListening = $false
try {
    $tcp = New-Object System.Net.Sockets.TcpClient
    $tcp.Connect("127.0.0.1", 6379)
    $tcp.Close()
    $RedisListening = $true
} catch {
    $RedisListening = $false
}

$CeleryProc = $null
if ($RedisListening -and (Test-Path $VenvCelery)) {
    Write-Host "Redis detected on port 6379 — starting Celery background worker (--pool=threads)..." -ForegroundColor Green
    $CeleryProc = Start-Process -FilePath $VenvCelery `
        -ArgumentList "-A", "app.celery_app:celery_app", "worker", "--workdir", "backend", "--pool=threads", "--concurrency=2", "--loglevel=info" `
        -WorkingDirectory $Root `
        -PassThru
} else {
    Write-Host "Redis not detected on port 6379 — using built-in local thread pool & SQLite cache." -ForegroundColor DarkGray
}

try {
    Write-Host "Starting RoadLabel ADAS UI on http://localhost:3000 ..." -ForegroundColor Cyan
    npm run dev
} finally {
    Write-Host "Stopping background AI services..." -ForegroundColor Yellow
    if ($FastApiProc -and -not $FastApiProc.HasExited) { Stop-Process -Id $FastApiProc.Id -Force }
    if ($CeleryProc -and -not $CeleryProc.HasExited) { Stop-Process -Id $CeleryProc.Id -Force }
}
