[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$ErrorActionPreference = "SilentlyContinue"

$all = Get-Content "data\kalshi_all_series.json" -Raw | ConvertFrom-Json
$allSet = @{}
foreach ($s in $all) { $allSet[$s.ticker] = $true }

$megaEarnings = @("KXEARNINGSMENTIONNVDA","KXEARNINGSMENTIONAAPL","KXEARNINGSMENTIONTSLA","KXEARNINGSMENTIONMSFT","KXEARNINGSMENTIONAMZN","KXEARNINGSMENTIONMETA","KXEARNINGSMENTIONGOOGL","KXEARNINGSMENTIONNFLX","KXEARNINGSMENTIONCOIN","KXEARNINGSMENTIONPLTR","KXEARNINGSMENTIONAMD","KXEARNINGSMENTIONDIS","KXEARNINGSMENTIONJPM","KXEARNINGSMENTIONWMT","KXEARNINGSMENTIONUBER","KXEARNINGSMENTIONHOOD","KXEARNINGSMENTIONSPOT","KXEARNINGSMENTIONSBUX","KXEARNINGSMENTIONCOST","KXEARNINGSMENTIONORCL")
$earningsList = @($megaEarnings | Where-Object { $allSet.ContainsKey($_) }) + @($all | Where-Object { $_.ticker -match "^KXEARNINGSMENTION" -and ($megaEarnings -notcontains $_.ticker) } | Select-Object -First 15 -ExpandProperty ticker)

$verticalSeries = [ordered]@{
    "Earnings Mentions"     = @($earningsList | Select-Object -Unique)
    "Media/Speech Mentions" = @($all | Where-Object { $_.category -eq "Mentions" -and $_.ticker -notmatch "^KXEARNINGSMENTION" } | Select-Object -First 35 -ExpandProperty ticker)
    "Awards (Oscars/Emmys)" = @(@("KXOSCARPIC","KXOSCARDIR","KXOSCARACTO","KXOSCARACTR","KXOSCARSUPACTO","KXOSCARSUPACTR","KXEMMYDRAMA","KXEMMYCOMEDY","KXGRAMMYAOTY","KXGRAMMYSOTY","KXGRAMMYROTY") + @($all | Where-Object { $_.category -eq "Entertainment" -and $_.ticker -match "^(KX)?(OSCAR|EMMY|GRAMMY|GG)" } | Select-Object -First 25 -ExpandProperty ticker) | Select-Object -Unique)
    "Music & Charts"        = @(@("KXTOPALBUM","KXTOPSONG","KXTOPARTIST","KXBBHOT100","KXBB200","KXTOPALBUMSPOTIFY","KXTOPSONGSPOTIFY") + @($all | Where-Object { $_.category -eq "Entertainment" -and $_.ticker -match "TOPALBUM|TOPSONG|TOPARTIST|SPOTIFY|BILLBOARD" } | Select-Object -First 20 -ExpandProperty ticker) | Select-Object -Unique)
    "Tech & AI Hype"        = @($all | Where-Object { $_.category -eq "Science and Technology" -and ($_.title -match "OpenAI|ChatGPT|Claude|Gemini|SpaceX|Starship|Apple|AI|model" -or $_.ticker -match "OPENAI|SPACEX|LLM|GPT|CLAUDE") } | Select-Object -First 25 -ExpandProperty ticker)
    "Weather (Daily Temp)"  = @("KXHIGHNY","KXHIGHCHI","KXHIGHMIA","KXHIGHAUS","KXHIGHLAX","KXHIGHPHIL","KXHIGHDEN")
    "Macro Control"         = @("KXCPI","KXCPIYOY","KXCPICORE","KXFED","KXGDP","KXUE","KXPAYROLLS","KXINX","KXNASDAQ100")
}

# Gentle 3-thread pool with 429 retry so Kalshi never rate-limits us
$pool = [RunspaceFactory]::CreateRunspacePool(1, 3)
$pool.Open()

$fetchMktsSB = {
    param($vName, $sTicker)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ErrorActionPreference = "SilentlyContinue"
    $out = @()
    foreach ($pair in @(
        @{ ep="markets"; url="https://api.elections.kalshi.com/trade-api/v2/markets?series_ticker=$sTicker&status=settled&limit=100" },
        @{ ep="historical/markets"; url="https://api.elections.kalshi.com/trade-api/v2/historical/markets?series_ticker=$sTicker&limit=100" }
    )) {
        for ($att = 0; $att -lt 3; $att++) {
            try {
                Start-Sleep -Milliseconds 90
                $r = Invoke-RestMethod -Uri $pair.url -TimeoutSec 10
                if ($r.markets) {
                    foreach ($m in $r.markets) {
                        $vol = if ($null -ne $m.volume_fp) { [double]$m.volume_fp } elseif ($null -ne $m.volume) { [double]$m.volume } else { 0.0 }
                        if (($m.result -eq "yes" -or $m.result -eq "no") -and ($vol -ge 300)) {
                            $m | Add-Member -NotePropertyName "vertical" -NotePropertyValue $vName -Force
                            $m | Add-Member -NotePropertyName "series_ticker" -NotePropertyValue $sTicker -Force
                            $m | Add-Member -NotePropertyName "source_endpoint" -NotePropertyValue $pair.ep -Force
                            $m | Add-Member -NotePropertyName "vol_num" -NotePropertyValue $vol -Force
                            $out += $m
                        }
                    }
                }
                break
            } catch {
                Start-Sleep -Milliseconds (500 * ($att + 1))
            }
        }
    }
    return $out
}

$jobs = @()
foreach ($vName in $verticalSeries.Keys) {
    foreach ($st in $verticalSeries[$vName]) {
        $ps = [PowerShell]::Create().AddScript($fetchMktsSB).AddArgument($vName).AddArgument($st)
        $ps.RunspacePool = $pool
        $jobs += [PSCustomObject]@{ Pipe = $ps; Result = $ps.BeginInvoke() }
    }
}

$byVertical = @{}
$seen = @{}
foreach ($j in $jobs) {
    if ($j.Result.AsyncWaitHandle.WaitOne(20000)) {
        try {
            $res = $j.Pipe.EndInvoke($j.Result)
            foreach ($m in $res) {
                if ($m -and $m.ticker -and (-not $seen.ContainsKey($m.ticker))) {
                    $seen[$m.ticker] = $true
                    if (-not $byVertical.ContainsKey($m.vertical)) { $byVertical[$m.vertical] = New-Object System.Collections.Generic.List[object] }
                    $byVertical[$m.vertical].Add($m)
                }
            }
        } catch {}
    } else { try { $j.Pipe.Stop() } catch {} }
    try { $j.Pipe.Dispose() } catch {}
}

# Select up to 110 recent liquid contracts per vertical, capped at 5 per event for maximum independent events!
$selectedMarkets = New-Object System.Collections.Generic.List[object]
foreach ($vName in $verticalSeries.Keys) {
    $lst = if ($byVertical.ContainsKey($vName)) { $byVertical[$vName] } else { @() }
    $sorted = @($lst | Sort-Object @{Expression={$_.source_endpoint -eq "markets"}; Descending=$true}, @{Expression={$_.close_time}; Descending=$true})
    $evCounts = @{}
    $picked = New-Object System.Collections.Generic.List[object]
    foreach ($m in $sorted) {
        if ($picked.Count -ge 110) { break }
        $ev = $m.event_ticker
        if (-not $evCounts.ContainsKey($ev)) { $evCounts[$ev] = 0 }
        if ($evCounts[$ev] -ge 5) { continue }
        $evCounts[$ev]++
        $picked.Add($m)
    }
    $evTotal = ($picked | Select-Object -ExpandProperty event_ticker -Unique).Count
    Write-Output "  [Markets] $vName : found $($lst.Count) -> selected $($picked.Count) contracts ($evTotal events)"
    foreach ($m in $picked) { $selectedMarkets.Add($m) }
}

Write-Output "Fetching OHLC + bid/ask candles for $($selectedMarkets.Count) contracts (3-thread paced)..."
$fetchCandleSB = {
    param($m)
    [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
    $ErrorActionPreference = "SilentlyContinue"
    $t0 = [DateTimeOffset]::Parse($m.open_time).ToUnixTimeSeconds()
    $t1 = [DateTimeOffset]::Parse($m.close_time).ToUnixTimeSeconds()
    if ($t1 -le $t0) { $t1 = $t0 + 86400 }
    if (($t1 - $t0) -gt (45 * 86400)) { $t0 = $t1 - (45 * 86400) }
    $interval = if (($t1 - $t0) -le (5 * 86400)) { 60 } else { 1440 }

    $u = if ($m.source_endpoint -eq "historical/markets") {
        "https://api.elections.kalshi.com/trade-api/v2/historical/markets/$($m.ticker)/candlesticks?period_interval=$interval&start_ts=$t0&end_ts=$t1"
    } else {
        "https://api.elections.kalshi.com/trade-api/v2/series/$($m.series_ticker)/markets/$($m.ticker)/candlesticks?period_interval=$interval&start_ts=$t0&end_ts=$t1"
    }
    $candles = @()
    for ($att = 0; $att -lt 3; $att++) {
        try {
            Start-Sleep -Milliseconds 110
            $r = Invoke-RestMethod -Uri $u -TimeoutSec 10
            if ($r.candlesticks) { $candles = $r.candlesticks }
            break
        } catch {
            Start-Sleep -Milliseconds (600 * ($att + 1))
        }
    }

    $norm = @()
    foreach ($c in $candles) {
        $pC = if ($null -ne $c.price.close_dollars) { $c.price.close_dollars } else { $c.price.close }
        $bC = if ($null -ne $c.yes_bid.close_dollars) { $c.yes_bid.close_dollars } else { $c.yes_bid.close }
        $aC = if ($null -ne $c.yes_ask.close_dollars) { $c.yes_ask.close_dollars } else { $c.yes_ask.close }
        $vol = if ($null -ne $c.volume_fp) { $c.volume_fp } else { $c.volume }
        $norm += [PSCustomObject]@{ ts = $c.end_period_ts; c = $pC; bid = $bC; ask = $aC; vol = $vol }
    }
    return [PSCustomObject]@{
        vertical = $m.vertical
        ticker = $m.ticker
        event_ticker = $m.event_ticker
        series_ticker = $m.series_ticker
        title = $m.title
        result = $m.result
        volume = $m.vol_num
        open_time = $m.open_time
        close_time = $m.close_time
        interval = $interval
        candles = $norm
    }
}

$cJobs = @()
foreach ($m in $selectedMarkets) {
    $ps = [PowerShell]::Create().AddScript($fetchCandleSB).AddArgument($m)
    $ps.RunspacePool = $pool
    $cJobs += [PSCustomObject]@{ Pipe = $ps; Result = $ps.BeginInvoke() }
}

$outPath = "$PWD\data\phase0_5_verticals.jsonl"
$writer = New-Object System.IO.StreamWriter($outPath, $false, [System.Text.Encoding]::UTF8)
$done = 0; $withC = 0
foreach ($j in $cJobs) {
    if ($j.Result.AsyncWaitHandle.WaitOne(20000)) {
        try {
            $res = $j.Pipe.EndInvoke($j.Result)
            if ($res) {
                if ($res.candles.Count -gt 0) { $withC++ }
                $writer.WriteLine(($res | ConvertTo-Json -Depth 5 -Compress))
            }
        } catch {}
    } else { try { $j.Pipe.Stop() } catch {} }
    try { $j.Pipe.Dispose() } catch {}
    $done++
    if ($done % 150 -eq 0) { $writer.Flush(); Write-Output "  Candles $done / $($cJobs.Count) (with candles: $withC)" }
}
$writer.Flush(); $writer.Close(); $pool.Close(); $pool.Dispose()
Write-Output "DONE Phase 0.5 Collection: $done contracts ($withC with candles) -> data\phase0_5_verticals.jsonl"
