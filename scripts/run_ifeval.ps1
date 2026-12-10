[CmdletBinding()]
param(
    [ValidateRange(1, 541)]
    [int]$Limit
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root '.venv-eval\Scripts\python.exe'
$HarnessVersion = '0.4.13'
if (-not (Test-Path -LiteralPath $Python)) {
    & py -3.12 -m venv (Join-Path $Root '.venv-eval')
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

& $Python -c "from importlib.metadata import distributions; d = next(distributions(name='lm_eval'), None); raise SystemExit(d is None or d.version != '$HarnessVersion')"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing lm-eval $HarnessVersion into .venv-eval"
    & $Python -m pip install "lm_eval[api,ifeval]==$HarnessVersion"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

$RunArgs = @()
if ($PSBoundParameters.ContainsKey('Limit')) { $RunArgs += '--limit', $Limit }
& $Python (Join-Path $PSScriptRoot 'ifeval_runner.py') @RunArgs
exit $LASTEXITCODE
