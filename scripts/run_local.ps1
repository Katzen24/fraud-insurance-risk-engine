$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$env:PYTHONPATH = (Get-Location).Path
if (-not $env:API_URL) { $env:API_URL = "http://127.0.0.1:8000" }
if (-not $env:PIPELINE_SOURCE) { $env:PIPELINE_SOURCE = "auto" }
$python = if (Test-Path ".venv/Scripts/python.exe") { (Resolve-Path ".venv/Scripts/python.exe").Path } else { "python" }

if (-not (Test-Path "data/risk_engine.db") -or -not (Test-Path "models/metrics.json")) {
    & $python -m src.pipeline --source $env:PIPELINE_SOURCE
}

$api = Start-Process $python -ArgumentList "-m", "uvicorn", "api.main:app", "--port", "8000" -PassThru -NoNewWindow
try {
    for ($i = 0; $i -lt 30; $i++) {
        try { Invoke-RestMethod "$env:API_URL/health" | Out-Null; break } catch { Start-Sleep -Seconds 1 }
    }
    & $python -m streamlit run app/dashboard.py --server.port 8501
}
finally {
    Stop-Process -Id $api.Id -ErrorAction SilentlyContinue
}
