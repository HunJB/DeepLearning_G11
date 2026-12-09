$ErrorActionPreference = 'Stop'
$url = 'http://127.0.0.1:8000/api/daemon/status'
function Read-SimStatus {
    try { Invoke-RestMethod -Uri $url -TimeoutSec 1 } catch { $null }
}

$process = $null
$status = Read-SimStatus
if ($null -eq $status) {
    $exe = $env:REACHY_SIM_DAEMON
    if (!$exe) {
        $command = Get-Command reachy-mini-daemon.exe -ErrorAction SilentlyContinue
        if ($command) { $exe = $command.Source }
    }
    if (!$exe -or !(Test-Path -LiteralPath $exe)) { throw 'Set REACHY_SIM_DAEMON to the installed reachy-mini-daemon.exe path.' }
    $process = Start-Process -FilePath $exe -ArgumentList '--sim','--no-media','--fastapi-host','127.0.0.1','--fastapi-port','8000','--no-preload-datasets','--no-goto-sleep-on-stop' -WindowStyle Normal -PassThru
    $deadline = (Get-Date).AddSeconds(25)
    while ((Get-Date) -lt $deadline) {
        $status = Read-SimStatus
        if ($status.state -in ('running', 'error') -or $process.HasExited) { break }
        Start-Sleep -Milliseconds 400
    }
}
if ($status.state -ne 'running' -or $status.simulation_enabled -ne $true) {
    if ($process -and !$process.HasExited) { Stop-Process -InputObject $process -ErrorAction SilentlyContinue }
    $detail = if ($status.error) { " $($status.error)" } else { '' }
    throw "MuJoCo simulator is not ready on local port 8000.$detail"
}
