# Stop the real A13 training run and every game it launched.
#
# Usage:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\stop_real_run.ps1
#
# It kills the training Python processes first (so no collector restarts a game
# behind your back), then the watchdog, then the TrackMania instances.

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$python = "C:\Users\eminha\miniconda3\envs\linesight\python.exe"

Write-Host "Stopping training python processes..."
Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $python } | ForEach-Object {
    Write-Host ("  kill python pid {0}" -f $_.Id)
    Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 3

Write-Host "Stopping TrackMania instances..."
Get-Process TmForever -ErrorAction SilentlyContinue | ForEach-Object {
    Write-Host ("  kill TmForever pid {0}" -f $_.Id)
    Stop-Process -Id $_.Id -Force -ErrorAction SilentlyContinue
}

Start-Sleep -Seconds 3

$pythonLeft = @(Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $python }).Count
$gamesLeft = @(Get-Process TmForever -ErrorAction SilentlyContinue).Count
$portsLeft = @(Get-NetTCPConnection -LocalPort 8477, 8478, 8479, 8480, 8481 -State Listen -ErrorAction SilentlyContinue).Count

Write-Host ""
Write-Host "python left = $pythonLeft"
Write-Host "games  left = $gamesLeft"
Write-Host "tmi ports listening = $portsLeft"

# Autonomous Training Mode: stopping the run also disables the 2h schedule.
& (Join-Path $PSScriptRoot "train_mode_control.ps1") -Off
