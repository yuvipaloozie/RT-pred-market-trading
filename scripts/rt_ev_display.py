"""Render the two return paths directly from the offline replay."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as dates
import matplotlib.pyplot as plt
import pandas as pd


def render():
    nav = pd.read_csv("data/rt_ev_daily.csv", index_col="date", parse_dates=True)
    palette = ["#131b26", "#2466de", "#de492b", "#008456", "#8157bf"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    fig.subplots_adjust(left=.065, right=.98, top=.72, bottom=.12, wspace=.19)
    fig.text(.035, .9, "RT  /  Five strategies at $10,000 each", fontsize=17, weight="bold")
    for ax, series, title, interval in zip(
        axes, [nav / 10000, nav.loc["2025"] / nav.loc["2024"].iloc[-1]],
        ["Full archive", "2025 only · rebased at January 1"], [6, 2]
    ):
        for (_, values), color in zip(series.items(), palette):
            ax.plot(values.index, (values - 1)*100, color=color, lw=1.55)
        ax.set_title(title, loc="left", fontsize=11, pad=10, weight="bold")
        ax.axhline(0, color="#88909b", lw=.7, zorder=0)
        ax.grid(axis="y", color="#e6ebee", lw=.65)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors="#526071", labelsize=9, pad=5)
        ax.yaxis.set_major_formatter("{x:g}%")
        ax.xaxis.set_major_locator(dates.MonthLocator(bymonth=range(1,13,interval)))
        ax.xaxis.set_major_formatter(dates.DateFormatter("%b ’%y" if interval == 6 else "%b"))
        ax.set_xlim(series.index[0], series.index[-1])
    fig.legend(axes[0].lines[:5], nav.columns, loc="upper left", ncol=5,
               bbox_to_anchor=(.027,.889), frameon=False, fontsize=10)
    fig.savefig(Path("assets/rt_ev_years.png"), dpi=155)


if __name__ == "__main__":
    render()

