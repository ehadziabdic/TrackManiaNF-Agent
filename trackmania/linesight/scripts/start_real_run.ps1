# Start the real A13 training run.
#
# Usage (from the linesight repo root, or anywhere):
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\start_real_run.ps1
#   powershell ... -File scripts\start_real_run.ps1 -Fresh     # delete the save folder first
#
# What it does:
#   1. refuses to start if a trainer or a game is already running
#   2. starts scripts\train.py with unbuffered output
#   3. starts scripts\keep_windows_alive.py so a minimized game window self-restores
#   4. starts scripts\snapshot_rotator.py so the checkpoint has a history
#   5. prints the PIDs and the log paths
#
# The trainer launches and restarts the game instances itself, so no manual
# pre-launch is needed. Stop everything with scripts\stop_real_run.ps1.

param(
    [switch]$Fresh,
    [string]$Config = "config"
)

$ErrorActionPreference = "Stop"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$python = "C:\Users\eminha\miniconda3\envs\linesight\python.exe"
if (-not (Test-Path $python)) {
    throw "Python not found at $python"
}

# Read the run name and collector count straight from config.py.
$configText = Get-Content (Join-Path $repo "config_files\$Config.py") -Raw
$runName = [regex]::Match($configText, '(?m)^run_name\s*=\s*"([^"]+)"').Groups[1].Value
$collectors = [regex]::Match($configText, '(?m)^gpu_collectors_count\s*=\s*(\d+)').Groups[1].Value
if (-not $runName) { throw "Could not read run_name from config_files\config.py" }
if (-not $collectors) { $collectors = "?" }

$logDir = Join-Path $repo "logs"
New-Item -ItemType Directory -Force -Path $logDir | Out-Null
$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
$outLog = Join-Path $logDir "train_$stamp.log"
$errLog = Join-Path $logDir "train_$stamp.err.log"

# Refuse to start on top of an existing session.
$busy = @()
$busy += Get-Process python -ErrorAction SilentlyContinue | Where-Object {
    $_.Path -eq $python
}
if ($busy) {
    $busy | Select-Object Id, ProcessName, StartTime | Format-Table -AutoSize | Out-String | Write-Host
    throw "A training Python process is already running. Stop it first with scripts\stop_real_run.ps1"
}
$games = Get-Process TmForever -ErrorAction SilentlyContinue
if ($games) {
    $games | Select-Object Id, @{n = "CPU_s"; e = { [math]::Round($_.CPU, 1) } } | Format-Table -AutoSize | Out-String | Write-Host
    throw "TrackMania is already running. Close it first (the trainer must own the game instances)."
}

if ($Fresh) {
    $saveDir = Join-Path $repo "save\$runName"
    if (Test-Path $saveDir) {
        Remove-Item $saveDir -Recurse -Force
        Write-Host "Deleted previous save folder: $saveDir"
    }
}

$env:PYTHONUNBUFFERED = "1"

Write-Host "Starting run '$runName' with $collectors collector(s)"
$trainer = Start-Process -FilePath $python `
    -ArgumentList @("scripts\train.py", "--config", $Config) `
    -WorkingDirectory $repo `
    -RedirectStandardOutput $outLog `
    -RedirectStandardError $errLog `
    -PassThru

$watchdog = Start-Process -FilePath $python `
    -ArgumentList "scripts/keep_windows_alive.py 2" `
    -WorkingDirectory $repo `
    -RedirectStandardOutput (Join-Path $logDir "watchdog_$stamp.log") `
    -RedirectStandardError (Join-Path $logDir "watchdog_$stamp.err.log") `
    -PassThru -WindowStyle Hidden

# 2026-11-12 Phase C: keep a rolling history of the checkpoint. The learner
# overwrites the same five files every five minutes, so a collapse used to
# leave no checkpoint from the minutes before it.
$rotator = Start-Process -FilePath $python `
    -ArgumentList "scripts/snapshot_rotator.py --run-name $runName" `
    -WorkingDirectory $repo `
    -RedirectStandardOutput (Join-Path $logDir "snapshot_$stamp.log") `
    -RedirectStandardError (Join-Path $logDir "snapshot_$stamp.err.log") `
    -PassThru -WindowStyle Hidden

# Autonomous Training Mode: starting the run also enables the 2h check
# schedule and resets its measurement window. Record-alert flags are preserved.
& (Join-Path $PSScriptRoot "train_mode_control.ps1") -On

Write-Host ""
Write-Host "trainer  pid = $($trainer.Id)"
Write-Host "watchdog pid = $($watchdog.Id)"
Write-Host "rotator  pid = $($rotator.Id)"
Write-Host "stdout log  = $outLog"
Write-Host "stderr log  = $errLog"
Write-Host "snapshot log = $(Join-Path $logDir "snapshot_$stamp.log")"
Write-Host ""
Write-Host "Follow it with:  Get-Content '$outLog' -Wait -Tail 40"
Write-Host "Stop it with:    powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_real_run.ps1"
