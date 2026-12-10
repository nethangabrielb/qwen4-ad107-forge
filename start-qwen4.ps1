# start-qwen4.ps1 — Launch tuned Qwen4-35B-A3B OpenAI-compatible server on 0.0.0.0:8080
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
python .\ad107_forge.py serve @args
