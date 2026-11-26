# TrackForge launcher: sets up dependencies on first run, then starts the API (8000) and UI (5173).
# Usage:  .\start.ps1            (or double-click start.bat)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$backend = Join-Path $root "backend"
$frontend = Join-Path $root "frontend"
$venvPy = Join-Path $backend ".venv\Scripts\python.exe"

if (-not (Test-Path (Join-Path $root ".env"))) {
    Copy-Item (Join-Path $root ".env.example") (Join-Path $root ".env")
    Write-Host "Created .env from .env.example (add MAPBOX_TOKEN for satellite imagery)." -ForegroundColor Yellow
}

if (-not (Test-Path $venvPy)) {
    Write-Host "Creating Python virtual environment..." -ForegroundColor Cyan
    $pyExe = "python"; $pyArgs = @()
    if (Get-Command py -ErrorAction SilentlyContinue) {
        foreach ($v in @("3.11", "3.12", "3.13", "3.14")) {
            & py "-$v" -c "import sys" 2>$null
            if ($LASTEXITCODE -eq 0) { $pyExe = "py"; $pyArgs = @("-$v"); break }
        }
    }
    & $pyExe @pyArgs -m venv (Join-Path $backend ".venv")
    & $venvPy -m pip install --upgrade pip -q
    & $venvPy -m pip install -r (Join-Path $backend "requirements.txt") -q
}

if (-not (Test-Path (Join-Path $frontend "node_modules"))) {
    Write-Host "Installing frontend packages..." -ForegroundColor Cyan
    Push-Location $frontend; npm install; Pop-Location
}

Write-Host "Starting API on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$api = Start-Process -FilePath $venvPy -ArgumentList @("-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload") `
    -WorkingDirectory $backend -NoNewWindow -PassThru

try {
    Write-Host "Starting UI on http://localhost:5173 ..." -ForegroundColor Cyan
    Push-Location $frontend
    npm run dev -- --open
}
finally {
    Pop-Location
    if ($api -and -not $api.HasExited) {
        Write-Host "Stopping API..." -ForegroundColor Cyan
        # uvicorn --reload spawns a child; kill the whole tree
        & taskkill /PID $api.Id /T /F | Out-Null
    }
}
