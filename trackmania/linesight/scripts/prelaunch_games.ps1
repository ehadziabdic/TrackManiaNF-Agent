param(
    [int]$Count = 4,
    [int]$BasePort = 8478,
    [int]$SpacingSeconds = 30
)

# Bring up several TrackMania instances one at a time, each on its own TMInterface
# port. Launching them sequentially with a pause is reliable on this machine,
# while letting the trainer launch them under load is not. The trainer then
# attaches to these games with LINESIGHT_ATTACH_EXISTING=1.

$TMLoader = "C:\Users\eminha\AppData\Local\TMLoader\TMLoader.exe"

function Get-GamePidForPort([int]$port) {
    Get-CimInstance Win32_Process -Filter "Name='TmForever.exe'" |
        Where-Object { $_.CommandLine -like "*custom_port $port*" } |
        Select-Object -First 1 -ExpandProperty ProcessId
}

function Test-PortListening([int]$port) {
    [bool](Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue)
}

function Launch-Game([int]$port) {
    $launch = 'powershell -executionPolicy bypass -command "& {' +
        " `$process = start-process -FilePath '$TMLoader'" +
        ' -PassThru -ArgumentList ' +
        "'run TmForever `"default`" /configstring=\`"set custom_port $port\`"';" +
        ' echo exit $process.id}'
    cmd /c $launch | Out-Null
}

for ($i = 0; $i -lt $Count; $i++) {
    $port = $BasePort + $i
    $ok = $false
    for ($attempt = 1; $attempt -le 3 -and -not $ok; $attempt++) {
        Write-Output "Slot $i port $port attempt $attempt"
        Launch-Game $port
        $deadline = (Get-Date).AddSeconds(60)
        while ((Get-Date) -lt $deadline) {
            if (Test-PortListening $port) { $ok = $true; break }
            Start-Sleep -Seconds 2
        }
        if (-not $ok) {
            $hungPid = Get-GamePidForPort $port
            if ($hungPid) { taskkill /PID $hungPid /F | Out-Null }
        }
    }
    if ($ok) {
        Write-Output "port $port READY pid=$(Get-GamePidForPort $port)"
    } else {
        Write-Output "port $port FAILED after 3 attempts"
    }
    Start-Sleep -Seconds $SpacingSeconds
}

Write-Output "---- final state ----"
for ($i = 0; $i -lt $Count; $i++) {
    $port = $BasePort + $i
    Write-Output ("port {0} listening={1}" -f $port, (Test-PortListening $port))
}
