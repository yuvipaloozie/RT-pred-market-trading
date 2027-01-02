"""Reproduce the README comparison from the frozen stop study's local inputs."""
from pathlib import Path
from types import SimpleNamespace

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
import pandas as pd

import exit_engine
import protected_sizing
import stop_caps


ACCOUNTS = [
    ("A2 Control", "A2", None, False, "#317411"),
    ("A2 Protected", "A2", None, True, "#185AC5"),
    ("S3-NO Protected", "S3-NO", 50, True, "#713EC1"),
]


def histories():
    study = stop_caps.load(".")
    rows = list(exit_engine.grid.load_rows().itertuples(index=False))
    data, scans = stop_caps.prepare(exit_engine, rows)
    frame = pd.DataFrame(index=pd.to_datetime(data.dates))
    frame.index.name = "date"
    for label, strategy, kelly, stop, _ in ACCOUNTS:
        # Capture the daily path from the planner without changing its hashed inputs.
        path = {}

        def replay(*args, **kwargs):
            metrics, trades = exit_engine.replay(*args, **kwargs, paths=True)
            path.update(metrics)
            return metrics, trades

        engine = SimpleNamespace(**{**vars(exit_engine), "replay": replay})
        row, _, trades = stop_caps.plan(engine, data, scans, strategy, kelly, 100, stop)
        expected, = [r for r in study["rows"] if r["strategy"] == strategy
                     and r["kelly_pct"] == kelly and r["portfolio_cap_pct"] == 100
                     and r["rule"] == ("relative60" if stop else "hold")]
        for key in ("net_pnl", "sharpe", "max_dd_pct", "films", "n_trades", "exit_legs"):
            if not np.isclose(row[key], expected[key], rtol=0, atol=1e-8):
                raise ValueError(f"{label} differs from stop study on {key}")
        frame[label] = path.pop("nav")
        if strategy == "S3-NO":
            frame["S3-NO Protected 6%"] = protected_sizing.build(
                data, scans, trades, frame[label], study["run_id"])
        path.pop("cash")
        print(label, path)
    return frame


def plot(nav):
    fig, (top, bottom) = plt.subplots(2, 1, sharex=True, figsize=(11, 5.7),
                                     gridspec_kw={"height_ratios": [2.2, 1]})
    fig.subplots_adjust(hspace=.29, left=.10, right=.97, top=.84, bottom=.10)
    fig.text(.10, .93, "Account value", fontsize=15, weight="bold")
    bottom.set_title("Drawdown", loc="left", fontsize=12, weight="bold", pad=9)
    colors = {label: color for label, _, _, _, color in ACCOUNTS}
    colors["S3-NO Protected 6%"] = "#D1660F"
    for label, color in colors.items():
        series = nav[label]
        drawdown = 100 * (series / series.cummax().clip(lower=10000) - 1)
        legend = label + " 3%" if label == "S3-NO Protected" else label
        top.plot(nav.index, series, color=color, lw=1.65, label=legend)
        bottom.plot(nav.index, drawdown, color=color, lw=1.25)
    top.legend(frameon=False, ncol=4, fontsize=9, loc="lower right", bbox_to_anchor=(1, 1.02))
    top.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    bottom.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}%"))
    bottom.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10]))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    for ax in (top, bottom):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e1e6ec")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#465260", labelsize=9, pad=7)
        ax.margins(x=.01)
    fig.savefig(Path("assets") / "paper_rules_replay.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    equity = histories()
    equity.to_csv("data/paper_rules_replay.csv", columns=[a[0] for a in ACCOUNTS], float_format="%.6f")
    plot(equity)
