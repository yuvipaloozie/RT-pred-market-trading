"""Frozen two-sided experiment for RT-05. No order or model updates."""
import json
from pathlib import Path


def append(panel):
    study = json.loads(Path("data/rt_ev_study.json").read_bytes())
    rows = study["accounts"]
    table = ["| Rule | Films | 2024 | 2025 | 2026 | Total | YES profit | NO profit |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in rows.items():
        years = [v["return_pct"] if v["films"] else None for v in row["annual"].values()]
        cells = [name, str(row["films"])] + ["—" if x is None else f"{x:+.2f}%" for x in years]
        cells.append(f"{row['return_pct']:+.2f}%")
        for side in ("YES", "NO"):
            leg = row["all"][side]
            cells.append(f"{leg['pnl']:+,.2f}" if leg["orders"] else "—")
        table.append("| " + " | ".join(cells) + " |")
    panel("Does buying YES as well as NO help?",
          """This separate experiment keeps A2 Protected and S3-NO at 3% as benchmarks. Each account starts with $10,000 and carries its balance forward. We keep the first eligible entry from T−14 to T−5, up to two strikes, 35–92¢ asks and the same downside stop. The four paper accounts stay unchanged.

**S3-EV** compares the probability of each outcome with its asking price. A 70% chance at a 65¢ ask leaves 5¢ before fees. S3 requires at least 3¢ after fees. **Adaptive** adjusts the market midpoint for recent pricing errors and gives S3 more weight when its forecasts help. It uses up to 30 settled films at the same days to close. **Conservative** also deducts one standard error of the average pricing error. That measures uncertainty about the average, not the risk of one film.

The first and last years are partial. Side profits are in dollars after costs. A dash means no orders.

""" + "\n".join(table) + """

S3-EV lost money on YES in every year. Neither adaptive rule cleared the YES hurdle. Conservative traded just one film. The chart resets the right panel to show 2025 separately. The two panels use different scales.""",
          """
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
ev = json.loads(Path('data/rt_ev_study.json').read_bytes())
ref = json.loads(Path('data/rt_final_accounts.json').read_bytes())
assert ev['source'] == ref['run_id'] and ev['panel_sha256'] == ref['panel_sha256']
daily = pd.read_csv('data/rt_ev_daily.csv', index_col='date', parse_dates=True)
for rule, row in ev['accounts'].items():
    assert abs(daily[rule].iloc[-1] - row['ending_equity']) < .01
    if rule in ('A2-Protected', 'S3-NO'):
        assert (daily[rule] - ref['results'][rule]['nav']).abs().max() < .0001
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.imshow(plt.imread('assets/rt_ev_years.png'))
ax.axis('off')
""")
    panel("Why did all five lose money in 2025?",
          """Across 30 films the market overestimated YES by 1.40 percentage points on average. S3 underestimated it by 2.13 points. A2 made just $37.64 at hypothetical midpoint prices held to settlement. Stops added $126.04, while spreads and fees cost $604.35. The result was a $440.67 loss.

S3-EV made $226.95 on four YES orders. One loss on *The Running Man* cost $289.09. Its NO orders lost another $598.16. The table separates the two sides by year.

Adaptive lost less but traded only ten films and made its last entry in July. In 20,000 random draws of ten S3-EV films, 38% did at least as well at their original sizes. We designed this test after seeing 2025. It gives little evidence that Adaptive identified a new market regime.

Full fills are an assumption. Limiting orders to 100 contracts reduced A2’s total return to 13.21% and S3-EV’s to 9.15%. Review the [annual results](../../data/rt_ev_annual.csv), [film totals](../../data/rt_ev_films.csv) or [orders](../../data/rt_ev_orders.csv).""",
          """
annual_ev = pd.read_csv('data/rt_ev_annual.csv')
assert (annual_ev.yes_pnl + annual_ev.no_pnl - annual_ev.net_pnl).abs().max() < .01
print(annual_ev[annual_ev.strategy == 'S3-EV'][['year','yes_orders','yes_pnl','no_orders','no_pnl']].to_string(index=False))
print('\\n2025 · dollars at original sizes')
print(annual_ev[annual_ev.year == 2025][['strategy','films','turnover','fees','net_pnl']].to_string(index=False))
""")

