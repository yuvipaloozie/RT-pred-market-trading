"use client";

import { useState } from "react";
import { fmtPct, fmtSignedUsd, fmtUsd } from "../lib/format";

const rules = ["A", "Light", "Half", "Steps"] as const;
type SizingResult = {
  strategy: string;
  horizon: number;
  ending_equity: number;
  return_pct: number;
  max_dd_pct: number;
  mean_fraction: number;
  reduced: number;
  n_trades: number;
  net_pnl: number;
};

export type SizingReport = {
  run_id: string;
  capital: number;
  depth: number;
  horizon: number;
  results: SizingResult[];
  comparisons: {horizon: number; strategy: string; control: string; mean: number; ci: number[]; p_adj: number}[];
};

export function SizingStudy({ report }: { report: SizingReport }) {
  const [days, setDays] = useState(report.horizon);
  const horizons = [...new Set(report.results.map(r => r.horizon))].sort((a, b) => b - a);
  const outcome = (name: string, horizon = days) =>
    report.results.find(r => r.strategy === name && r.horizon === horizon)!;
  const benchmark = outcome("A");
  return (
    <section className="mb-7 space-y-4 border-b border-[var(--border)] pb-6 tabular-nums">
      <h1 className="text-2xl font-semibold tracking-tight">Smaller stakes on the same NO trades</h1>
      <p className="text-sm text-[var(--ink-secondary)]">
        A is a simplified NO benchmark. It risks 3% per film and differs from the original S3 strategy.
        Each simulation starts with {fmtUsd(report.capital, 0)} and assumes up to {report.depth.toLocaleString()} contracts at the quoted price. Historical depth is unknown.
      </p>
      <div className="grid gap-5 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5 lg:grid-cols-[2fr_3fr]">
        <div>
          <h2 className="mb-2 font-semibold">Total return by entry day</h2>
          <table className="w-full text-right text-xs sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="text-left">Rule</th>
                {horizons.map(h => <th key={h}>
                  <button type="button" aria-pressed={h === days} aria-label={`Sizing at T minus ${h}`}
                    className="cursor-pointer rounded-md px-2 py-2 font-medium hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]"
                    onClick={() => setDays(h)}>T−{h}</button>
                </th>)}
              </tr>
            </thead>
            <tbody>{rules.map(name => (
              <tr key={name} className="border-b border-[var(--border)] last:border-none">
                <th className="py-2.5 text-left font-medium" scope="row">{name}</th>
                {horizons.map(h => <td key={h} className={h === days ? "font-semibold text-[var(--ink)]" : "text-[var(--ink-secondary)]"}>
                  {outcome(name, h).return_pct.toFixed(2)}%
                </td>)}
              </tr>
            ))}</tbody>
          </table>
        </div>
        <div className="min-w-0">
          <h2 className="mb-2 font-semibold">T−{days} · {benchmark.n_trades} trades</h2>
          <table className="w-full text-right text-[11px] sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="py-2 text-left">Rule</th><th>Avg. stake</th><th>Equity</th><th>vs A</th><th>Max DD</th></tr>
            </thead>
            <tbody>{rules.map(name => {
              const r = outcome(name);
              const diff = r.net_pnl - benchmark.net_pnl;
              return (
                <tr key={name} className="border-b border-[var(--border)] last:border-none">
                  <th className="py-2.5 text-left font-medium" scope="row">{name}</th>
                  <td>{fmtPct(r.mean_fraction, 2)}</td><td>{fmtUsd(r.ending_equity)}</td>
                  <td className={diff < 0 ? "text-[var(--negative)]" : diff > 0 ? "text-[var(--positive)]" : ""}>
                    {name === "A" ? "—" : fmtSignedUsd(diff)}
                  </td>
                  <td>{r.max_dd_pct.toFixed(2)}%</td>
                </tr>
              );
            })}</tbody>
          </table>
        </div>
        <p className="border-t border-[var(--border)] pt-3 text-sm leading-relaxed text-[var(--ink-secondary)] lg:col-span-2">
          When the model puts YES more than 20 points above break-even, Light risks 2.25% and Half risks 1.5%.
          Steps cuts the stake to 2.25% above 10 points and 1.5% above 30. All other trades keep 3%, including those without a forecast.
        </p>
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">T−{days} · Did the timing of the cuts help?</summary>
        <p className="my-3 text-xs text-[var(--ink-secondary)]">
          Each control uses its rule’s average stake on every trade. That average was known only after the replay.
          Differences are per eligible film, including skipped trades. Intervals group films by closing week.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[490px] text-right text-xs">
            <thead><tr><th className="text-left">Rule</th><th>Trades cut</th><th>Fixed return</th><th>Difference / film</th><th>95% interval</th><th>Adjusted p</th></tr></thead>
            <tbody>{rules.slice(1).map(name => {
              const fixed = outcome("Flat" + name);
              const pair = report.comparisons.find(c => c.horizon === days && c.strategy === name && c.control === fixed.strategy)!;
              return <tr key={name} className="border-t border-[var(--border)]">
                <th scope="row" className="py-2 text-left">{name}</th><td>{outcome(name).reduced}</td>
                <td>{fixed.return_pct.toFixed(2)}%</td><td>{fmtSignedUsd(pair.mean)}</td>
                <td>{fmtSignedUsd(pair.ci[0])} to {fmtSignedUsd(pair.ci[1])}</td><td>{pair.p_adj.toFixed(3)}</td>
              </tr>;
            })}</tbody>
          </table>
        </div>
        <p className="mt-2 text-xs text-[var(--ink-secondary)]">Exploratory sizing replay · Run {report.run_id}</p>
      </details>
    </section>
  );
}
