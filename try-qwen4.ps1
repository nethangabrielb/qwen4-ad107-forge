# try-qwen4.ps1 — One-command launcher: auto-starts local Qwen4 server if needed, then opens streaming chat UI
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Test-Qwen4Server {
    try {
        $resp = Invoke-WebRequest -Uri "http://127.0.0.1:8080/v1/models" -UseBasicParsing -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

if (-not (Test-Qwen4Server)) {
    Write-Host "[try-qwen4] Local server not detected on 127.0.0.1:8080 — starting Qwen4-35B-A3B in background..." -ForegroundColor Cyan
    Start-Process -FilePath "powershell.exe" `
        -ArgumentList "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "start-qwen4.ps1") `
        -WorkingDirectory $PSScriptRoot `
        -WindowStyle Minimized

    Write-Host -NoNewline "[try-qwen4] Waiting for model load & readiness (http://127.0.0.1:8080/v1)" -ForegroundColor Yellow
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        Write-Host -NoNewline "."
        if (Test-Qwen4Server) {
            $ready = $true
            break
        }
    }
    Write-Host ""
    if (-not $ready) {
        Write-Host "[try-qwen4] ERROR: Server did not become ready within 90s. Check the minimized server window or run .\start-qwen4.ps1 directly." -ForegroundColor Red
        exit 1
    }
    Write-Host "[try-qwen4] Server ready!" -ForegroundColor Green
}

python .\chat_qwen4.py @args
