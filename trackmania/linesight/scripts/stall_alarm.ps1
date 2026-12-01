# Stall alarm for the A13 training run.
#
# The run can die without any process exiting: a collector crashes, the learner
# keeps waiting forever, and the log simply stops growing. That happened on
# 2026-11-08 at 05:55 and went unnoticed for 7.5 hours. This script watches the
# log and the trainer process, and speaks up when training stops producing data.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stall_alarm.ps1
#   powershell ... -File scripts\stall_alarm.ps1 -Telegram          # also send to the phone
#   powershell ... -File scripts\stall_alarm.ps1 -Once              # one check, then exit
#   powershell ... -File scripts\stall_alarm.ps1 -StallMinutes 5 -IntervalSeconds 30
#
# Exit codes with -Once: 0 healthy, 1 stalled or trainer missing.

param(
    [int]$IntervalSeconds = 60,
    [int]$StallMinutes = 10,
    [switch]$Telegram,
    [switch]$Once
)

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$logDir = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stateLog = Join-Path $logDir "stall_alarm.log"
$tgSend = "C:\Users\eminha\.config\opencode\scripts\tg-send.ps1"

function Write-State {
    param([string]$Message)
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    Add-Content -Path $stateLog -Value $line
    Write-Host $line
}

function Get-TrainerProcess {
    Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" -ErrorAction SilentlyContinue |
        Where-Object {
            $_.CommandLine -and (
                $_.CommandLine -like "*scripts\train.py*" -or
                $_.CommandLine -like "*scripts/train.py*"
            )
        } |
        Select-Object -First 1
}

function Get-NewestTrainLog {
    Get-ChildItem $logDir -Filter "train_*.log" -File -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -notlike "*.err.log" } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
}

function Get-LastNmg {
    param([string]$Path)
    if (-not (Test-Path $Path)) { return $null }
    $m = Select-String -Path $Path -Pattern "NMG=(\d+)" -ErrorAction SilentlyContinue |
        Select-Object -Last 1
    if ($m) { return [int]$m.Matches[0].Groups[1].Value }
    return $null
}

function Get-ActiveGames {
    @(Get-Process TmForever -ErrorAction SilentlyContinue).Count
}

function Send-Alert {
    param([string]$Text)
    if ($Telegram -and (Test-Path $tgSend)) {
        try {
            & $tgSend -Text $Text | Out-Null
        } catch {
            Write-State "telegram send failed: $($_.Exception.Message)"
        }
    }
}

$alerted = $false
$lastNmg = $null
$lastNmgChange = Get-Date

Write-State "stall alarm started, interval ${IntervalSeconds}s, stall threshold ${StallMinutes} min, telegram=$([bool]$Telegram)"

while ($true) {
    $trainer = Get-TrainerProcess
    $trainLog = Get-NewestTrainLog

    if (-not $trainer) {
        if (-not $alerted) {
            Write-State "ALERT trainer process is not running"
            Send-Alert "Training stopped: no trainer process. Check the PC."
            $alerted = $true
        }
        if ($Once) { exit 1 }
        Start-Sleep -Seconds $IntervalSeconds
        continue
    }

    if (-not $trainLog) {
        if (-not $alerted) {
            Write-State "ALERT no training log found"
            Send-Alert "Training stopped: no training log found."
            $alerted = $true
        }
        if ($Once) { exit 1 }
        Start-Sleep -Seconds $IntervalSeconds
        continue
    }

    $nmg = Get-LastNmg -Path $trainLog.FullName
    if ($null -ne $nmg -and $nmg -ne $lastNmg) {
        $lastNmg = $nmg
        $lastNmgChange = Get-Date
    }

    $idleMinutes = ((Get-Date) - $trainLog.LastWriteTime).TotalMinutes
    $games = Get-ActiveGames

    if ($idleMinutes -ge $StallMinutes) {
        if (-not $alerted) {
            Write-State ("ALERT no log output for {0:N1} min, nmg={1}, games={2}, trainer pid={3}" -f $idleMinutes, $nmg, $games, $trainer.ProcessId)
            Send-Alert ("Training stalled: no output for {0:N0} min. NMG={1}, games={2}. Trainer is alive but idle." -f $idleMinutes, $nmg, $games)
            $alerted = $true
        }
    } else {
        if ($alerted) {
            Write-State "recovered, log is moving again"
            $alerted = $false
        }
        Write-State ("ok nmg={0} idle={1:N1} min games={2} trainer={3}" -f $nmg, $idleMinutes, $games, $trainer.ProcessId)
    }

    if ($Once) {
        if ($alerted) { exit 1 } else { exit 0 }
    }

    Start-Sleep -Seconds $IntervalSeconds
}
