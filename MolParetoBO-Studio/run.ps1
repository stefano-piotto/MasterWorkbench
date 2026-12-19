$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    & (Join-Path $projectRoot "setup.ps1")
}

Set-Location -LiteralPath $projectRoot
& $venvPython -m streamlit run app.py --server.port 8521
