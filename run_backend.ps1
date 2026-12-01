# Start the real VocaSight backend in the ~/.venvs/vocasight env (Python 3.10).
# Usage (from anywhere):  .\run_backend.ps1 [-Port 8000] [-BindHost 127.0.0.1] [-Reload]
param(
    [int]$Port = 8000,
    [string]$BindHost = "127.0.0.1",
    [switch]$Reload
)
$ErrorActionPreference = "Stop"

$venv = Join-Path $HOME ".venvs\vocasight"
$activate = Join-Path $venv "Scripts\Activate.ps1"
if (-not (Test-Path $activate)) {
    Write-Error "Env not found: $venv. See engine/README.md (Setup, step 1)."
}
& $activate

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Warning "ffmpeg not on PATH: /transcribe will return 503 model_not_ready."
}

$env:PYTHONUTF8 = "1"
Set-Location $PSScriptRoot   # repo root, so 'backend.main' is importable

$uvicornArgs = @("-m", "uvicorn", "backend.main:app", "--host", $BindHost, "--port", "$Port")
if ($Reload) { $uvicornArgs += @("--reload", "--reload-dir", "backend") }
# uvicorn logs to stderr; with "Stop", PowerShell 5.1 turns redirected native stderr into a
# terminating error and kills the server, so relax it for the server run.
$ErrorActionPreference = "Continue"
python @uvicornArgs
exit $LASTEXITCODE
