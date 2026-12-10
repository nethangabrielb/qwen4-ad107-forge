# qwen4.ps1 — One-word toggle & controller for local Qwen4-35B-A3B server
# Usage:
#   qwen4           Toggle server: start if stopped, stop everything cleanly if running
#   qwen4 start     Start server in background and wait until ready
#   qwen4 stop      Stop server + engine process tree cleanly (frees all VRAM & RAM)
#   qwen4 restart   Stop and start fresh
#   qwen4 chat      Start if needed and open streaming terminal chat UI
#   qwen4 status    Show server state + live RTX 4050 VRAM & DDR5 RAM
#   qwen4 logs      Show recent server log output
param(
    [Parameter(Position = 0)]
    [string]$Action = "toggle",
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ExtraArgs
)

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot
$LogOut = Join-Path $Root "qwen4_server.log"
$LogErr = Join-Path $Root "qwen4_server.err.log"
$PidFile = Join-Path $Root "qwen4.pid"

function Get-Qwen4Processes {
    Get-CimInstance Win32_Process | Where-Object {
        ($_.Name -eq "basalt.exe" -and $_.CommandLine -match "Qwen4-35B-A3B|serve") -or
        ($_.Name -eq "python.exe" -and $_.CommandLine -match "ad107_forge\.py\s+serve|Basalt-Ada\\serve|serve\\__main__\.py|serve\.server")
    }
}

function Test-Qwen4Health {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8080/health" -TimeoutSec 2
        return $resp
    } catch {
        return $null
    }
}

function Show-BriefHardware {
    try {
        $gpu = (& nvidia-smi --query-gpu=memory.used,memory.total,memory.free --format=csv,noheader,nounits 2>$null).Trim()
        $os = Get-CimInstance Win32_OperatingSystem
        $freeRam = [math]::Round($os.FreePhysicalMemory / 1MB, 2)
        $totRam = [math]::Round($os.TotalVisibleMemorySize / 1MB, 2)
        Write-Host "  VRAM: $gpu MiB (used, total, free) | RAM: $freeRam / $totRam GiB free" -ForegroundColor DarkGray
    } catch {}
}

function Stop-Qwen4Server {
    $procs = @(Get-Qwen4Processes)
    if (Test-Path $PidFile) {
        $savedPid = (Get-Content $PidFile -ErrorAction SilentlyContinue | Select-Object -First 1)
        if ($savedPid -match "^\d+$") {
            $p = Get-Process -Id ([int]$savedPid) -ErrorAction SilentlyContinue
            if ($p -and -not ($procs | Where-Object { $_.ProcessId -eq $p.Id })) {
                $procs += [PSCustomObject]@{ ProcessId = $p.Id; Name = $p.ProcessName }
            }
        }
    }

    if ($procs.Count -eq 0) {
        Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
        Write-Host "[qwen4] Server is already stopped." -ForegroundColor Yellow
        Show-BriefHardware
        return
    }

    Write-Host "[qwen4] Stopping Qwen4 server ($($procs.Count) process(es))..." -ForegroundColor Yellow
    foreach ($pr in $procs) {
        Stop-Process -Id $pr.ProcessId -Force -ErrorAction SilentlyContinue
    }
    # Wait up to 6s for VRAM/RAM release
    for ($i = 0; $i -lt 12; $i++) {
        Start-Sleep -Milliseconds 500
        if (@(Get-Qwen4Processes).Count -eq 0) { break }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Write-Host "[qwen4] Stopped cleanly. All VRAM & RAM released." -ForegroundColor Green
    Show-BriefHardware
}

function Start-Qwen4Server {
    $existing = @(Get-Qwen4Processes)
    if ($existing.Count -gt 0 -or (Test-Qwen4Health)) {
        Write-Host "[qwen4] Server is already running at http://127.0.0.1:8080/v1" -ForegroundColor Green
        Show-BriefHardware
        return
    }

    Write-Host "[qwen4] Starting Qwen4-35B-A3B server in background..." -ForegroundColor Cyan
    Show-BriefHardware

    # Rotate/clear previous logs so `qwen4 logs` stays fresh
    "" | Set-Content $LogOut -Encoding UTF8
    "" | Set-Content $LogErr -Encoding UTF8

    $proc = Start-Process -FilePath "python" `
        -ArgumentList "`"$Root\ad107_forge.py`" serve" `
        -WorkingDirectory $Root `
        -WindowStyle Hidden `
        -RedirectStandardOutput $LogOut `
        -RedirectStandardError $LogErr `
        -PassThru

    $proc.Id | Set-Content $PidFile -Encoding ASCII

    Write-Host -NoNewline "[qwen4] Loading model into RTX 4050 + DDR5" -ForegroundColor Yellow
    $ready = $false
    for ($i = 0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        Write-Host -NoNewline "."
        if ($proc.HasExited) {
            Write-Host ""
            Write-Host "[qwen4] ERROR: Server exited early (code $($proc.ExitCode)). Last log lines:" -ForegroundColor Red
            Get-Content $LogOut, $LogErr -Tail 20 -ErrorAction SilentlyContinue
            Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
            exit 1
        }
        $h = Test-Qwen4Health
        if ($h -and ($h.loaded -eq $true -or $h.status -eq "ok")) {
            if ($h.loaded -eq $true) {
                $ready = $true
                break
            }
        }
    }
    Write-Host ""
    if (-not $ready) {
        Write-Host "[qwen4] Still loading after 90s — check 'qwen4 logs' or 'qwen4 status'." -ForegroundColor Yellow
        exit 1
    }

    Write-Host "[qwen4] ONLINE -> http://127.0.0.1:8080/v1" -ForegroundColor Green
    Show-BriefHardware
    Write-Host "  Tip: Run 'qwen4 chat' to chat, or run 'qwen4' again anytime to stop everything." -ForegroundColor Cyan
}

switch ($Action.ToLowerInvariant()) {
    "toggle" {
        if (@(Get-Qwen4Processes).Count -gt 0 -or (Test-Qwen4Health)) {
            Stop-Qwen4Server
        } else {
            Start-Qwen4Server
        }
    }
    "start" { Start-Qwen4Server }
    "stop"  { Stop-Qwen4Server }
    "restart" {
        Stop-Qwen4Server
        Start-Qwen4Server
    }
    "chat" {
        if (-not (Test-Qwen4Health)) { Start-Qwen4Server }
        & python (Join-Path $Root "chat_qwen4.py") @ExtraArgs
    }
    "status" {
        $h = Test-Qwen4Health
        $procs = @(Get-Qwen4Processes)
        if ($h -and $h.loaded -eq $true) {
            Write-Host "[qwen4] RUNNING (http://127.0.0.1:8080/v1) | model: $($h.model) | ctx: $($h.max_context) | procs: $($procs.Count)" -ForegroundColor Green
        } elseif ($procs.Count -gt 0) {
            Write-Host "[qwen4] STARTING / BUSY ($($procs.Count) process(es))" -ForegroundColor Yellow
        } else {
            Write-Host "[qwen4] STOPPED" -ForegroundColor DarkYellow
        }
        Show-BriefHardware
    }
    "logs" {
        if (Test-Path $LogOut) {
            Write-Host "=== stdout ($LogOut) ===" -ForegroundColor Cyan
            Get-Content $LogOut -Tail 35
        }
        if ((Test-Path $LogErr) -and ((Get-Item $LogErr).Length -gt 2)) {
            Write-Host "=== stderr ($LogErr) ===" -ForegroundColor Yellow
            Get-Content $LogErr -Tail 20
        }
    }
    default {
        Write-Host "Usage: qwen4 [toggle|start|stop|restart|chat|status|logs]" -ForegroundColor Cyan
    }
}
