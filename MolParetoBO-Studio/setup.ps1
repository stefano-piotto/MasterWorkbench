$ErrorActionPreference = "Stop"

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$venvPython = Join-Path $projectRoot ".venv\Scripts\python.exe"

if (Test-Path -LiteralPath $venvPython) {
    Write-Host "Environment already exists at $venvPython"
} else {
    $bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
    if (Test-Path -LiteralPath $bundledPython) {
        $pythonExe = $bundledPython
    } else {
        $pythonCommand = Get-Command python -ErrorAction SilentlyContinue
        if (-not $pythonCommand) {
            throw "Python 3.10+ was not found. Install Python and run this script again."
        }
        $pythonExe = $pythonCommand.Source
    }
    Write-Host "Creating the project environment…"
    & $pythonExe -m venv (Join-Path $projectRoot ".venv")
    & $venvPython -m pip install --upgrade pip
}

Write-Host "Synchronizing project dependencies…"
& $venvPython -m pip install -r (Join-Path $projectRoot "requirements.txt")
Write-Host "Setup complete. Run .\run.ps1"
