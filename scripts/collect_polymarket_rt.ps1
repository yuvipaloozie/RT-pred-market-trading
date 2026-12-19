[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ErrorActionPreference = "SilentlyContinue"
Write-Output "Collecting closed Polymarket Rotten Tomatoes events..."

$eventsById = @{}
for ($page = 1; $page -le 12; $page++) {
    $u = "https://gamma-api.polymarket.com/public-search?q=Rotten%20Tomatoes&events_status=closed&limit_per_type=50&page=$page"
    try {
        $r = Invoke-RestMethod -Uri $u -TimeoutSec 15
        if (-not $r.events -or $r.events.Count -eq 0) { break }
        $added = 0
        foreach ($ev in $r.events) {
            if ($ev.closed -eq $true -and ($ev.title -match "Rotten Tomatoes") -and (-not $eventsById.ContainsKey([string]$ev.id))) {
                $eventsById[[string]$ev.id] = $ev
                $added++
            }
        }
        Write-Output "Page $page -> total closed RT events: $($eventsById.Count) (+$added)"
        if ($added -eq 0) { break }
    } catch {
        Write-Output "Page $page err: $($_.Exception.Message)"
        break
    }
}

# Flatten markets and fetch CLOB daily price history in parallel
$mktList = @()
foreach ($ev in $eventsById.Values) {
    if (-not $ev.markets) { continue }
    foreach ($m in $ev.markets) {
        $toks = $null
        $outs = $null
        try { $toks = $m.clobTokenIds | ConvertFrom-Json } catch {}
        try { $outs = $m.outcomePrices | ConvertFrom-Json } catch {}
        if (-not $toks -or $toks.Count -lt 1 -or -not $outs -or $outs.Count -lt 2) { continue }
        $yesFinal = [double]$outs[0]
        if ($yesFinal -ne 0.0 -and $yesFinal -ne 1.0) { continue }
        $mktList += [PSCustomObject]@{
            event_id = [string]$ev.id
            event_title = $ev.title
            event_vol = [double]($ev.volume)
            end_date = if ($m.endDate) { $m.endDate } else { $ev.endDate }
            closed_time = $m.closedTime
            market_id = [string]$m.id
            question = $m.question
            group_title = $m.groupItemTitle
            yes_token = [string]$toks[0]
            y = [int]$yesFinal
            volume = [double]($m.volumeNum)
        }
    }
}

Write-Output "Flattened $($mktList.Count) resolved Polymarket RT contracts across $($eventsById.Count) events. Fetching CLOB histories..."

$pool = [RunspaceFactory]::CreateRunspacePool(1, 10)
$pool.Open()
$sb = {
    param($m)
    $ErrorActionPreference = "SilentlyContinue"
    $u = "https://clob.polymarket.com/prices-history?market=$($m.yes_token)&interval=all&fidelity=1440"
    $hist = @()
    try {
        $r = Invoke-RestMethod -Uri $u -TimeoutSec 10
        if ($r.history) { $hist = $r.history }
    } catch {}
    return [PSCustomObject]@{
        event_id = $m.event_id
        event_title = $m.event_title
        event_vol = $m.event_vol
        end_date = $m.end_date
        closed_time = $m.closed_time
        market_id = $m.market_id
        question = $m.question
        group_title = $m.group_title
        y = $m.y
        volume = $m.volume
        history = $hist
    }
}

$jobs = @()
foreach ($m in $mktList) {
    $ps = [PowerShell]::Create().AddScript($sb).AddArgument($m)
    $ps.RunspacePool = $pool
    $jobs += [PSCustomObject]@{ Pipe = $ps; Result = $ps.BeginInvoke() }
}

$outPath = "$PWD\data\polymarket_rt_markets.jsonl"
$writer = New-Object System.IO.StreamWriter($outPath, $false, [System.Text.Encoding]::UTF8)
$done = 0; $withHist = 0
foreach ($j in $jobs) {
    if ($j.Result.AsyncWaitHandle.WaitOne(12000)) {
        try {
            $res = $j.Pipe.EndInvoke($j.Result)
            if ($res) {
                if ($res.history.Count -gt 0) { $withHist++ }
                $writer.WriteLine(($res | ConvertTo-Json -Depth 5 -Compress))
            }
        } catch {}
    } else { try { $j.Pipe.Stop() } catch {} }
    try { $j.Pipe.Dispose() } catch {}
    $done++
}
$writer.Flush(); $writer.Close(); $pool.Close(); $pool.Dispose()
Write-Output "DONE Polymarket: $done contracts ($withHist with daily price history) -> data\polymarket_rt_markets.jsonl"
