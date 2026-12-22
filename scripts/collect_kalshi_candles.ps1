param([switch]$Backfill)
$mkts = Get-Content "data\kalshi_rt_markets.json" -Raw | ConvertFrom-Json
$fin = $mkts | Where-Object { $_.status -in "finalized","settled" }
if ($Backfill) {
    $saved = (Get-Content data/kalshi_rt_candles.jsonl | ConvertFrom-Json).ticker
    $fin = $fin | Where-Object { $_.ticker -notin $saved }
}
Write-Output "Fetching $($fin.Count) finalized contracts"

$pool = [RunspaceFactory]::CreateRunspacePool(1, 10)
$pool.Open()

$scriptBlock = {
    param($m)
    $ErrorActionPreference = "SilentlyContinue"
    $t0 = [DateTimeOffset]::Parse($m.open_time).ToUnixTimeSeconds()
    $t1 = [DateTimeOffset]::Parse($m.close_time).ToUnixTimeSeconds()
    if ($t1 -le $t0) { $t1 = $t0 + 86400 }
    if (($t1 - $t0) -gt (90 * 86400)) { $t0 = $t1 - (90 * 86400) }

    $u = if ($m.source_endpoint -eq "historical/markets") {
        "https://api.elections.kalshi.com/trade-api/v2/historical/markets/$($m.ticker)/candlesticks?period_interval=1440&start_ts=$t0&end_ts=$t1"
    } else {
        "https://api.elections.kalshi.com/trade-api/v2/series/$($m.series_ticker)/markets/$($m.ticker)/candlesticks?period_interval=1440&start_ts=$t0&end_ts=$t1"
    }

    $candles = @()
    for ($attempt = 0; $attempt -lt 2; $attempt++) {
        try {
            $r = Invoke-RestMethod -Uri $u -TimeoutSec 8
            if ($r.candlesticks) { $candles = $r.candlesticks }
            break
        } catch {
            Start-Sleep -Milliseconds 300
        }
    }

    $normCandles = @()
    foreach ($c in $candles) {
        $pClose = if ($null -ne $c.price.close_dollars) { $c.price.close_dollars } else { $c.price.close }
        $pOpen  = if ($null -ne $c.price.open_dollars)  { $c.price.open_dollars }  else { $c.price.open }
        $pHigh  = if ($null -ne $c.price.high_dollars)  { $c.price.high_dollars }  else { $c.price.high }
        $pLow   = if ($null -ne $c.price.low_dollars)   { $c.price.low_dollars }   else { $c.price.low }
        $pMean  = if ($null -ne $c.price.mean_dollars)  { $c.price.mean_dollars }  else { $c.price.mean }
        $bClose = if ($null -ne $c.yes_bid.close_dollars) { $c.yes_bid.close_dollars } else { $c.yes_bid.close }
        $aClose = if ($null -ne $c.yes_ask.close_dollars) { $c.yes_ask.close_dollars } else { $c.yes_ask.close }
        $vol    = if ($null -ne $c.volume_fp) { $c.volume_fp } else { $c.volume }
        $oi     = if ($null -ne $c.open_interest_fp) { $c.open_interest_fp } else { $c.open_interest }
        $normCandles += [PSCustomObject]@{
            ts = $c.end_period_ts
            o = $pOpen; h = $pHigh; l = $pLow; c = $pClose; mean = $pMean
            bid = $bClose; ask = $aClose; vol = $vol; oi = $oi
        }
    }

    return [PSCustomObject]@{
        ticker = $m.ticker
        event_ticker = $m.event_ticker
        series_ticker = $m.series_ticker
        title = $m.title
        subtitle = $m.subtitle
        floor_strike = $m.floor_strike
        strike_type = $m.strike_type
        result = $m.result
        expiration_value = $m.expiration_value
        volume = [double]$m.volume_fp
        open_time = $m.open_time
        close_time = $m.close_time
        source_endpoint = $m.source_endpoint
        candles = $normCandles
    }
}

$jobs = @()
foreach ($m in $fin) {
    $ps = [PowerShell]::Create().AddScript($scriptBlock).AddArgument($m)
    $ps.RunspacePool = $pool
    $jobs += [PSCustomObject]@{ Pipe = $ps; Result = $ps.BeginInvoke() }
}

$outPath = "$PWD\data\kalshi_rt_candles.jsonl"
if ($Backfill) { $outPath = "$PWD/data/phase6_extra_candles.jsonl" }
$writer = New-Object System.IO.StreamWriter($outPath, $false, [System.Text.Encoding]::UTF8)

$done = 0
$withCandles = 0
$timedOut = 0
foreach ($j in $jobs) {
    $ok = $j.Result.AsyncWaitHandle.WaitOne(12000)
    if ($ok) {
        try {
            $res = $j.Pipe.EndInvoke($j.Result)
            if ($res) {
                if ($res.candles.Count -gt 0) { $withCandles++ }
                $writer.WriteLine(($res | ConvertTo-Json -Depth 5 -Compress))
            }
        } catch {}
    } else {
        $timedOut++
        try { $j.Pipe.Stop() } catch {}
    }
    try { $j.Pipe.Dispose() } catch {}
    $done++
    if ($done % 200 -eq 0) {
        $writer.Flush()
        Write-Output "Collected $done / $($jobs.Count) (with candles: $withCandles, timedOut: $timedOut)"
    }
}
$writer.Flush()
$writer.Close()
$pool.Close()
$pool.Dispose()
Write-Output "Collected $done ($withCandles with candles, $timedOut timed out) -> $outPath"
