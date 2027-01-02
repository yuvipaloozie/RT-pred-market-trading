param([int]$CollectorId, [string]$Interpreter)
$ErrorActionPreference = "Stop"
Set-Location -LiteralPath (Split-Path $PSScriptRoot -Parent)
$job = Get-CimInstance Win32_Process -Filter "ProcessId=$CollectorId"
if ($job -and $job.CommandLine -match ' -m optimism.quotes$') {
    Wait-Process -Id $CollectorId
}
& $Interpreter -u -m optimism.publish finish
if ($LASTEXITCODE -ne 0) { throw "OT refresh failed. See the finalization log." }
