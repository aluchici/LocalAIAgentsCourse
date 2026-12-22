# One-time setup on Windows (PowerShell). Fine-tuning (lab 2.2) needs WSL2 - see README.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
if (-not (Test-Path .venv)) { python -m venv .venv }
. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python data\generate_data.py
Write-Host "`nSetup done. Next:`n  .\.venv\Scripts\Activate.ps1`n  (start the Ollama app)`n  python scripts\download_models.py`n  python scripts\start_services.py`n  jupyter lab labs"
