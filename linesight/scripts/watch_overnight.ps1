# Independent overnight telemetry for the A13 real run.
# Samples every 5 minutes and appends one CSV row per sample.
# Read-only: it never touches the trainer, the games, or the config.
param(
    [string]$LogFile = "logs\train_20261108_035647.log",
    [string]$CsvOut  = "logs\overnight_watch.csv",
    [int]$TrainerPid = 14068,
    [string]$StopAt   = "08:00"
)

$ErrorActionPreference = "SilentlyContinue"

function Get-LastNmg {
    $m = Select-String -Path $LogFile -Pattern "NMG=(\d+)" | Select-Object -Last 1
    if ($m) { return [int]$m.Matches[0].Groups[1].Value }
    return -1
}

if (-not (Test-Path $CsvOut)) {
    "timestamp,nmg,rate_per_s,rate_per_min,games,ports,batch_ms_avg,loss_last,grad_last,save_age_min,trainer_alive" |
        Set-Content -Encoding UTF8 $CsvOut
}

$stopTime = [datetime]::Today.Add([timespan]::Parse($StopAt))
if ($stopTime -lt (Get-Date)) { $stopTime = $stopTime.AddDays(1) }

$prevNmg = Get-LastNmg
$prevStamp = Get-Date

while ((Get-Date) -lt $stopTime) {
    Start-Sleep -Seconds 300

    $trainer = Get-Process -Id $TrainerPid -ErrorAction SilentlyContinue
    $alive = if ($trainer) { "yes" } else { "no" }

    $nmg = Get-LastNmg
    $now = Get-Date
    $dt = ($now - $prevStamp).TotalSeconds
    if ($dt -le 0) { $dt = 300 }
    $dNmg = if ($nmg -ge 0 -and $prevNmg -ge 0) { $nmg - $prevNmg } else { 0 }
    $perS = [math]::Round($dNmg / $dt, 2)
    $perMin = [math]::Round($perS * 60, 0)
    $prevNmg = $nmg
    $prevStamp = $now

    $games = @(Get-Process -Name TmForever -ErrorAction SilentlyContinue).Count
    $ports = @(Get-NetTCPConnection -LocalPort 8478, 8479 -State Listen -ErrorAction SilentlyContinue).Count

    $batchLines = Select-String -Path $LogFile -Pattern "^\s*B\s+loss" | Select-Object -Last 20
    $batchAvg = ""
    $lossLast = ""
    $gradLast = ""
    if ($batchLines.Count -gt 0) {
        $times = @()
        foreach ($bl in $batchLines) {
            $m = [regex]::Match($bl.Line, "([0-9]+\.[0-9]+)\s*$")
            if ($m.Success) { $times += [double]$m.Groups[1].Value }
        }
        if ($times.Count -gt 0) { $batchAvg = [math]::Round(($times | Measure-Object -Average).Average, 1) }
        $last = $batchLines[-1].Line
        $lm = [regex]::Match($last, "loss=([0-9.eE+\-]+)")
        if ($lm.Success) { $lossLast = $lm.Groups[1].Value }
        $gm = [regex]::Match($last, "grad_norm=([0-9.eE+\-]+)")
        if ($gm.Success) { $gradLast = $gm.Groups[1].Value }
    }

    $saveAge = ""
    $save = Get-ChildItem "save\a13_iqn_v1" -File -ErrorAction SilentlyContinue |
        Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($save) { $saveAge = [math]::Round(($now - $save.LastWriteTime).TotalMinutes, 1) }

    $row = "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10}" -f `
        $now.ToString("yyyy-MM-dd HH:mm:ss"), $nmg, $perS, $perMin, $games, $ports, $batchAvg, $lossLast, $gradLast, $saveAge, $alive
    $row | Add-Content -Encoding UTF8 $CsvOut

    if ($alive -eq "no") { break }
}
