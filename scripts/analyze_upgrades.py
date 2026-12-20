import json, re, sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(".pylibs").resolve()))
import numpy as np
import pandas as pd

# 1. Kalshi OFI analysis
ofi = pd.DataFrame([json.loads(l) for l in open("data/kalshi_rt_ofi.jsonl", encoding="utf-8-sig") if l.strip()])
cnd = [json.loads(l) for l in open("data/kalshi_rt_candles.jsonl", encoding="utf-8-sig") if l.strip()]

def parse_ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None

def snap7(cs, ct):
    tgt = ct - 7 * 86400
    best = None
    for c in cs:
        ts = c.get("ts")
        if ts is None or ts > tgt:
            continue
        p = float(c["c"]) if c.get("c") not in (None, "") else None
        b = float(c["bid"]) if c.get("bid") not in (None, "") else None
        a = float(c["ask"]) if c.get("ask") not in (None, "") else None
        if p is None and b is not None and a is not None and a > 0:
            p = 0.5 * (b + a)
        if p is not None and 0 < p < 1 and (best is None or ts > best["ts"]):
            best = {"ts": ts, "p": p, "bid": b if b is not None else max(0.01, p - 0.02)}
    return best

krows = []
for r in cnd:
    if r.get("result") not in ("yes", "no"):
        continue
    ct = parse_ts(r.get("close_time"))
    s7 = snap7(sorted(r.get("candles") or [], key=lambda x: x.get("ts") or 0), ct)
    if s7:
        y = 1 if r["result"] == "yes" else 0
        no_ask = min(max(1.0 - s7["bid"], 0.01), 0.99)
        fee = 0.07 * no_ask * (1.0 - no_ask)
        krows.append({
            "ticker": r["ticker"], "event": r["event_ticker"], "y": y, "p7": s7["p"],
            "yp": y - s7["p"], "no_roi_tkr": ((1 - y) - no_ask - fee) / no_ask,
            "strike": float(r["floor_strike"]) if r.get("floor_strike") is not None else np.nan,
        })

kdf = pd.DataFrame(krows).merge(ofi, on="ticker", how="inner")
kdf = kdf[kdf["n_trades_pre5d"] >= 5].copy()
print("=== KALSHI PRE-EMBARGO ORDER FLOW (n>=5 trades) ===")
print(f"Contracts: {len(kdf)} across {kdf['event'].nunique()} movies | Mean YES taker share: {kdf['yes_taker_share'].mean()*100:.1f}% | Median: {kdf['yes_taker_share'].median()*100:.1f}%")
kdf["ofi_regime"] = pd.cut(kdf["yes_taker_share"], [-0.01, 0.40, 0.60, 1.01], labels=["NO-Heavy (<40%)", "Balanced (40-60%)", "YES-Heavy (>60%)"])
print(kdf.groupby("ofi_regime", observed=True).agg(n=("ticker", "count"), movies=("event", "nunique"), mean_yp=("yp", "mean"), tkr_roi=("no_roi_tkr", "mean")))
# Also check selective Short-YES (5-70c) by OFI regime
sel = kdf[(kdf["p7"] >= 0.05) & (kdf["p7"] <= 0.70)]
print("\nSelective Short-YES (5-70c) by OFI Regime:")
print(sel.groupby("ofi_regime", observed=True).agg(n=("ticker", "count"), movies=("event", "nunique"), mean_yp=("yp", "mean"), tkr_roi=("no_roi_tkr", "mean")))

# 2. Polymarket 174-movie universe audit
pm = pd.DataFrame([json.loads(l) for l in open("data/polymarket_rt_markets.jsonl", encoding="utf-8-sig") if l.strip()])
print("\n=== POLYMARKET RESOLVED RT UNIVERSE ===")
print(f"Contracts: {len(pm)} across {pm['event_id'].nunique()} unique movies | Total Vol: ${pm['volume'].sum():,.0f}")

def parse_thresh(q):
    m = re.search(r"(?:at least|above|over|>=?)\s*(\d{2})", str(q), re.I)
    return int(m.group(1)) if m else None

pm["thresh"] = pm["question"].apply(parse_thresh)
pm_th = pm.dropna(subset=["thresh"])
print(f"Threshold-style contracts: {len(pm_th)} across {pm_th['event_id'].nunique()} movies")
print(pm_th.groupby("thresh").agg(n=("y", "count"), yes_rate=("y", "mean")).loc[lambda d: d["n"] >= 15])
