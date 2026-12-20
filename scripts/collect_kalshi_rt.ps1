$ErrorActionPreference = "SilentlyContinue"
$seriesList = Get-Content "data\kalshi_rt_series.json" -Raw | ConvertFrom-Json
$allMarkets = @{}
$i = 0
$total = $seriesList.Count

foreach ($s in $seriesList) {
    $i++
    $st = $s.ticker
    foreach ($ep in @("historical/markets", "markets")) {
        $cursor = ""
        do {
            $url = "https://api.elections.kalshi.com/trade-api/v2/$ep`?series_ticker=$st&limit=100"
            if ($cursor) { $url += "&cursor=$cursor" }
            try {
                $resp = Invoke-RestMethod -Uri $url -TimeoutSec 15
                if ($resp.markets) {
                    foreach ($m in $resp.markets) {
                        if (-not $allMarkets.ContainsKey($m.ticker)) {
                            $m | Add-Member -NotePropertyName "series_ticker" -NotePropertyValue $st -Force
                            $m | Add-Member -NotePropertyName "source_endpoint" -NotePropertyValue $ep -Force
                            $allMarkets[$m.ticker] = $m
                        }
                    }
                }
                $cursor = $resp.cursor
            } catch {
                $cursor = ""
            }
        } while ($cursor)
    }
    if ($i % 40 -eq 0) {
        Write-Output "Processed $i / $total series -> $($allMarkets.Count) markets collected so far"
    }
}

$marketList = $allMarkets.Values
Write-Output "TOTAL UNIQUE MARKETS: $($marketList.Count)"
$finalized = $marketList | Where-Object { $_.status -eq "finalized" -or $_.status -eq "settled" }
$events = ($finalized | Select-Object -ExpandProperty event_ticker -Unique)
Write-Output "FINALIZED MARKETS: $($finalized.Count) across $($events.Count) unique events"

$marketList | ConvertTo-Json -Depth 6 | Set-Content -Path "data\kalshi_rt_markets.json" -Encoding UTF8
Write-Output "Saved data\kalshi_rt_markets.json"
