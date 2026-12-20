$ErrorActionPreference = "SilentlyContinue"
# Load finalized Kalshi markets that have candle histories (our 375 core contracts across ~88 movies)
$lines = Get-Content "data\kalshi_rt_candles.jsonl" -Encoding UTF8
$targets = @()
foreach ($l in $lines) {
    if (-not $l.Trim()) { continue }
    $obj = $l | ConvertFrom-Json
    if ($obj.candles -and $obj.candles.Count -gt 0 -and ($obj.result -eq "yes" -or $obj.result -eq "no")) {
        $targets += $obj
    }
}
Write-Output "Fetching pre-embargo tick trades (taker_side) for $($targets.Count) Kalshi RT contracts..."

$pool = [RunspaceFactory]::CreateRunspacePool(1, 8)
$pool.Open()

$sb = {
    param($m)
    $ErrorActionPreference = "SilentlyContinue"
    $closeTs = [DateTimeOffset]::Parse($m.close_time).ToUnixTimeSeconds()
    $cutoffTs = $closeTs - (5 * 86400)  # strictly pre-embargo trades (t <= T-5d)
    $ep = if ($m.source_endpoint -eq "historical/markets") { "historical/trades" } else { "markets/trades" }
    $u = "https://api.elections.kalshi.com/trade-api/v2/$ep`?ticker=$($m.ticker)&max_ts=$cutoffTs&limit=500"

    $trades = @()
    try {
        $r = Invoke-RestMethod -Uri $u -TimeoutSec 10
        if ($r.trades) { $trades = $r.trades }
    } catch {}
    # Fallback to historical/trades if markets/trades returned empty
    if ($trades.Count -eq 0 -and $ep -ne "historical/trades") {
        try {
            $u2 = "https://api.elections.kalshi.com/trade-api/v2/historical/trades?ticker=$($m.ticker)&max_ts=$cutoffTs&limit=500"
            $r2 = Invoke-RestMethod -Uri $u2 -TimeoutSec 10
            if ($r2.trades) { $trades = $r2.trades }
        } catch {}
    }

    $yesVol = 0.0; $noVol = 0.0; $yesCnt = 0; $noCnt = 0
    foreach ($tr in $trades) {
        $sz = if ($null -ne $tr.count_fp) { [double]$tr.count_fp } elseif ($null -ne $tr.count) { [double]$tr.count } else { 0.0 }
        if ($tr.taker_side -eq "yes") { $yesVol += $sz; $yesCnt++ }
        elseif ($tr.taker_side -eq "no") { $noVol += $sz; $noCnt++ }
    }
    $totVol = $yesVol + $noVol
    $ofiVol = if ($totVol -gt 0) { ($yesVol - $noVol) / $totVol } else { $null }
    $yesShare = if ($totVol -gt 0) { $yesVol / $totVol } else { $null }

    return [PSCustomObject]@{
        ticker = $m.ticker
        event_ticker = $m.event_ticker
        n_trades_pre5d = $trades.Count
        yes_taker_vol = [Math]::Round($yesVol, 2)
        no_taker_vol = [Math]::Round($noVol, 2)
        yes_taker_cnt = $yesCnt
        no_taker_cnt = $noCnt
        yes_taker_share = $yesShare
        ofi_vol = $ofiVol
    }
}

$jobs = @()
foreach ($m in $targets) {
    $ps = [PowerShell]::Create().AddScript($sb).AddArgument($m)
    $ps.RunspacePool = $pool
    $jobs += [PSCustomObject]@{ Pipe = $ps; Result = $ps.BeginInvoke() }
}

$outPath = "$PWD\data\kalshi_rt_ofi.jsonl"
$writer = New-Object System.IO.StreamWriter($outPath, $false, [System.Text.Encoding]::UTF8)
$done = 0; $withTr = 0
foreach ($j in $jobs) {
    if ($j.Result.AsyncWaitHandle.WaitOne(12000)) {
        try {
            $res = $j.Pipe.EndInvoke($j.Result)
            if ($res) {
                if ($res.n_trades_pre5d -gt 0) { $withTr++ }
                $writer.WriteLine(($res | ConvertTo-Json -Compress))
            }
        } catch {}
    } else { try { $j.Pipe.Stop() } catch {} }
    try { $j.Pipe.Dispose() } catch {}
    $done++
    if ($done % 100 -eq 0) { $writer.Flush(); Write-Output "OFI collected $done / $($jobs.Count) (with pre-5d trades: $withTr)" }
}
$writer.Flush(); $writer.Close(); $pool.Close(); $pool.Dispose()
Write-Output "DONE Kalshi OFI: $done contracts ($withTr with pre-5d trades) -> data\kalshi_rt_ofi.jsonl"
