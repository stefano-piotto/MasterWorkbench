$ErrorActionPreference = "Stop"

$appRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$localPython = Join-Path $appRoot ".venv\Scripts\python.exe"
$legacyPython = "C:\Users\Utente\Documents\Codex\2026-09-30\i-w\outputs\MolParetoBO-Web\.venv\Scripts\python.exe"

if (Test-Path -LiteralPath $localPython) {
    $pythonExe = $localPython
} elseif (Test-Path -LiteralPath $legacyPython) {
    $pythonExe = $legacyPython
} else {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python was not found. Run .\setup.ps1 first."
    }
    $pythonExe = $pythonCommand.Source
}

Set-Location -LiteralPath $appRoot
& $pythonExe -m streamlit run app.py --server.address 127.0.0.1 --server.port 8522

