# Thin wrapper - all options:  .\scripts\download_models.ps1 --help
Set-Location (Join-Path $PSScriptRoot "..")
python scripts\download_models.py @args
