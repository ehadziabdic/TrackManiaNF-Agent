# Turn the autonomous Training Mode 2h schedule on, off, or inspect it.
#
# Start and stop handles this for you:
#   scripts\start_real_run.ps1  -> -On
#   scripts\stop_real_run.ps1   -> -Off
#
# Manual use:
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_mode_control.ps1 -Status
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_mode_control.ps1 -On
#   powershell -NoProfile -ExecutionPolicy Bypass -File scripts\train_mode_control.ps1 -Off

param(
    [switch]$On,
    [switch]$Off,
    [switch]$Status
)

$ErrorActionPreference = "Continue"

$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$python = "C:\Users\eminha\miniconda3\envs\linesight\python.exe"
$stateScript = Join-Path $repo "scripts\train_mode_state.py"
$checkScript = Join-Path $repo "scripts\train_mode_check.py"
$taskName = "A13 Training Mode 2h Check"

function Get-TaskState {
    $t = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    if ($t) { return $t.State } else { return "absent" }
}

function Ensure-Task {
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) { return }
    $now = Get-Date
    $next = $now.Date.AddHours([math]::Floor($now.Hour / 2) * 2)
    if ($next -le $now) { $next = $next.AddHours(2) }
    $action = New-ScheduledTaskAction -Execute $python -Argument ('"' + $checkScript + '"')
    $trigger = New-ScheduledTaskTrigger -Once -At $next `
        -RepetitionInterval (New-TimeSpan -Hours 2) `
        -RepetitionDuration (New-TimeSpan -Days 3650)
    $settings = New-ScheduledTaskSettingsSet `
        -ExecutionTimeLimit (New-TimeSpan -Minutes 15) `
        -StartWhenAvailable `
        -MultipleInstances IgnoreNew
    try {
        Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger `
            -Settings $settings -Force -ErrorAction Stop | Out-Null
        Write-Host "schedule task created (first run $($next.ToString('yyyy-MM-dd HH:mm')))"
    } catch {
        Write-Host "WARN: could not create Windows schedule task: $_"
        Write-Host "      The OpenChamber task b1513b28 may still drive checks; verify in its UI."
    }
}

if ($On) {
    & $python $stateScript on
    Ensure-Task
    try {
        Enable-ScheduledTask -TaskName $taskName -ErrorAction Stop | Out-Null
        Write-Host "schedule: ON (task '$taskName')"
    } catch {
        Write-Host "WARN: could not enable Windows schedule task: $_"
    }
}

if ($Off) {
    & $python $stateScript off
    if (Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue) {
        try {
            Disable-ScheduledTask -TaskName $taskName -ErrorAction Stop | Out-Null
            Write-Host "schedule: OFF (task '$taskName' disabled)"
        } catch {
            Write-Host "WARN: could not disable Windows schedule task: $_"
        }
    } else {
        Write-Host "schedule: OFF (no Windows task to disable)"
    }
}

if ($Status -or (-not $On -and -not $Off)) {
    & $python $stateScript status
    Write-Host "windows task state: $(Get-TaskState)"
}
