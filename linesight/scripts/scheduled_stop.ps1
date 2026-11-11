# Stop the A13 run at a fixed time, then retire the stall alarm.
#
# Registered as a one-time Scheduled Task by the assistant on 2026-11-09.
# It is deliberately separate from stop_real_run.ps1 so the alarm does not
# send a false "trainer died" alert ten minutes after a planned stop.

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$log = Join-Path $repo "logs\scheduled_stop.log"

function Write-Line {
    param([string]$Text)
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Text
    Add-Content -Path $log -Value $line
    Write-Host $line
}

Write-Line "scheduled stop fired"

& (Join-Path $repo "scripts\stop_real_run.ps1") 2>&1 | ForEach-Object { Write-Host $_ }

Start-Sleep -Seconds 2

# The alarm is a powershell process, it is not touched by stop_real_run.ps1.
$alarms = Get-CimInstance Win32_Process -Filter "Name = 'powershell.exe'" -ErrorAction SilentlyContinue |
    Where-Object { $_.CommandLine -and $_.CommandLine -like "*stall_alarm.ps1*" }
foreach ($a in $alarms) {
    Write-Line ("stopping stall alarm pid {0}" -f $a.ProcessId)
    Stop-Process -Id $a.ProcessId -Force -ErrorAction SilentlyContinue
}

$python = "C:\Users\eminha\miniconda3\envs\linesight\python.exe"
$pythonLeft = @(Get-Process python -ErrorAction SilentlyContinue | Where-Object { $_.Path -eq $python }).Count
$gamesLeft = @(Get-Process TmForever -ErrorAction SilentlyContinue).Count
$portsLeft = @(Get-NetTCPConnection -LocalPort 8477, 8478, 8479, 8480, 8481 -State Listen -ErrorAction SilentlyContinue).Count

Write-Line ("done: python={0} games={1} ports={2}" -f $pythonLeft, $gamesLeft, $portsLeft)
