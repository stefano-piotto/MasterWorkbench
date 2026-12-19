$ErrorActionPreference = "Stop"

$appRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $appRoot ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $venvPython)) {
    $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
    if (-not $pythonCommand) {
        throw "Python 3 was not found on PATH. Install Python 3.10+ and retry."
    }
    & $pythonCommand.Source -m venv (Join-Path $appRoot ".venv")
}

& $venvPython -m pip install --upgrade pip
& $venvPython -m pip install -r (Join-Path $appRoot "requirements.txt")
Write-Output "Setup complete. Start the app with .\run.ps1"

