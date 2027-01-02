"""Read-only audit of the $10k protected accounts. No replay engine imports."""
from collections import defaultdict
from datetime import date, timedelta
import json
from pathlib import Path


DAY = 86400
START = 1_000_000  # cents
CONTROLS = ("A2-Protected", "S3-NO")


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _fee(qty, cents):
    # Round up once per order, including orders at the stop bid.
    return -(-7 * qty * cents * (100-cents) // 10_000)


def _sale(quotes, entry, last, yes, paid):
    """Stop after a 60% loss. A later positive bid must exist before close."""
    trigger = None
    for ts, (bid, ask) in sorted(quotes.items()):
        if not entry < ts < last:
            continue
        price = round(bid*100) if yes else 100-round(ask*100)
        if price <= 0:
            continue
        if trigger is not None:
            return trigger, ts, price
        if price*5 <= paid*2:
            trigger = ts
    return trigger, None, 0


def _balances(data, metrics, flows, marks):
    cash, locked = START, 0
    costs, balances = defaultdict(int), {}
    # Entry debits precede cash releases at equal timestamps.
    for ts, release, event, stake, receipts in sorted(flows):
        if release:
            cash += receipts
            locked -= stake
        else:
            costs[event] += stake
            _check(costs[event] <= (cash+locked)*3//100, "3% film cap exceeded")
            cash -= stake
            locked += stake
        _check(min(cash, locked) >= 0, "Unfunded position or duplicate release")
        balances[ts//DAY] = cash
    _check(len(metrics["cash"]) == len(metrics["nav"]) == len(data.dates), "Calendar length")
    balance = START
    for i, day in enumerate(data.dates):
        d = data.day0+i
        _check(day == (date(1970, 1, 1)+timedelta(days=d)).isoformat(), "Missing UTC day")
        balance = balances.get(d, balance)
        _check(metrics["cash"][i] == balance/100, "Daily cash "+day)
        _check(abs(metrics["nav"][i]-balance/100-marks[d]) <= 1e-6, "Daily NAV "+day)
    _check(locked == 0 and balance == cash and metrics["ending_equity"] == cash/100
           and metrics["net_pnl"] == (cash-START)/100, "Unreconciled equity")


def verify(data, scans, metrics, trades, name, *, parity=False):
    """Reconstruct each fill, fee, contractual payoff and daily midpoint from bars."""
    rows = {}
    for (ts, film), group in scans:
        for r in group:
            key = r.ticker, ts
            _check(key not in rows and (ts,film) == (r.entry_ts,r.event_id), "Scan identity")
            _check(5 <= r.horizon_days <= 14 and 0 <= r.close_ts-ts-DAY*r.horizon_days < DAY
                   and r.opened <= r.snapshot_ts <= ts < r.close_ts < r.label_ts
                   and ts-r.snapshot_ts <= DAY, "Invalid entry clock")
            for col in ("s3_train_ts","film_train_ts","max_train_ts","production_ts","wiki_ts"):
                _check(0 <= getattr(r,col,0) < ts, "Late input "+col)
            rows[key] = r
    marks, flows, entries, legs, seen = defaultdict(float), [], {}, defaultdict(list), set()
    for t in trades:
        ticker, entry, qty = t["ticker"], t["entry_ts"], t["qty"]
        r = rows[ticker,entry]
        _check(ticker not in seen and 0 < qty == int(qty), "Invalid or repeated order")
        seen.add(ticker)
        _check(data.day0*DAY <= entry < r.label_ts < (data.day0+len(data.dates))*DAY,
               "Order outside account timeline")
        _check(entries.setdefault(r.event_id,entry) == entry, "Reentry")
        _check(all(t[c] == getattr(r,c) for c in ("event_id","strike","snapshot_ts","label_ts","close_ts")),
               "Trade metadata mismatch")
        _check(t["side"] in (("NO",) if name in CONTROLS else ("YES","NO")), "Invalid side")
        yes = t["side"] == "YES"
        siblings = legs[r.event_id]
        _check(len(siblings) < 2, "More than two strikes")
        for other_yes, strike in siblings:
            _check(strike != r.strike and (other_yes == yes or (r.strike < strike) == yes),
                   "Duplicate or contradictory strikes")
        siblings.append((yes,r.strike))
        quotes = data.bars[ticker][1]
        bid, ask = quotes[r.snapshot_ts]
        _check((bid,ask) == (r.yes_bid,r.yes_ask) and r.embargo_proxy_ok
               and 0 < bid < ask < 1 and ask-bid <= .06000001, "Ineligible quote")
        paid = round(100*ask) if yes else 100-round(100*bid)
        cost = _fee(qty,paid)
        stake = qty*paid+cost
        _check(35 <= paid <= 92 and (t["price"],t["fee"],t["stake"]) ==
               (paid/100,cost/100,stake/100), "Incorrect entry price, fee or stake")
        if name != "A2-Protected":
            prob = r.p_s3 if yes else 1-r.p_s3
            margin = r.ev_uncertainty if name == "S3-Conservative" else 0.
            _check(0 <= prob <= 1 and margin >= 0 and round(prob-margin,4)-stake/(100*qty) >= .03-1e-9,
                   "Insufficient entry EV")
        trigger, sale, price = _sale(quotes,entry,min(r.close_ts,r.label_ts),yes,paid)
        fee = _fee(qty,price)
        _check((t["trigger_ts"],t["exit_ts"],t["exit_qty"],t["exit_price"],t["exit_fee"]) ==
               (trigger,sale,qty if sale else 0,price/100 if sale else None,fee/100), "Stop mismatch")
        win = r.outcome_yes if yes else 1-r.outcome_yes
        receipts = qty*price-fee if sale else qty*100*win
        _check(win == t["win"] and t["pnl"] == (receipts-stake)/100, "Incorrect payout")
        end = sale or r.label_ts
        flows.extend([(entry,0,r.event_id,stake,0),(end,1,r.event_id,stake,receipts)])
        for d in range(entry//DAY,end//DAY):
            last = min((d+1)*DAY-1,r.close_ts)
            mark = sum(quotes[max(ts for ts in quotes if ts <= last)])/2
            marks[d] += qty*(mark if yes else 1-mark)
    _balances(data,metrics,flows,marks)
    _check(len(trades) == metrics["n_trades"] and len(entries) == metrics["films"], "Account counts")
    if parity and name in CONTROLS:
        old = json.loads(Path("data/rt_final_accounts.json").read_bytes())
        ref = old["results"][name]
        _check(list(data.dates) == old["dates"] and all(metrics[k] == ref[k] for k in
               ("nav","cash","contracts","n_trades","films","exited","entry_fees","exit_fees")),
               "Control differs from repaired archive")
    return dict(days=len(data.dates),orders=len(trades),films=len(entries),
                parity=bool(parity and name in CONTROLS))
