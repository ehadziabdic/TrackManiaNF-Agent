# One-shot resume helper: after the reboot, wait for the desktop, start the A13 run,
# start the Telegram stall alarm, then delete this task so it never runs again.
$ErrorActionPreference = "SilentlyContinue"

Start-Sleep -Seconds 120
Set-Location "C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight"

& powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\start_real_run.ps1"
Start-Sleep -Seconds 25

Start-Process powershell `
    -ArgumentList '-NoLogo', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', 'scripts\stall_alarm.ps1', '-Telegram' `
    -WorkingDirectory "C:\Users\eminha\Documents\Projects\RL\Trackmania\linesight" `
    -WindowStyle Hidden

Unregister-ScheduledTask -TaskName "A13ResumeOnce" -Confirm:$false
