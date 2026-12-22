"use client";

import { useState } from "react";
import { fmtSignedUsd, fmtUsd } from "../lib/format";

type Result = {
  horizon: number;
  threshold: number | null;
  n_trades: number;
  wins: number;
  ending_equity: number;
  max_dd_pct: number;
  avoided_losses: number;
  missed_wins: number;
  loss_saved: number;
  profit_missed: number;
};

export type VetoReport = {
  run_id: string;
  capital: number;
  depth: number;
  horizon: number;
  focus: number;
  results: Result[];
  comparisons: { horizon: number; threshold: number; mean: number; ci: number[]; p_raw: number; p_adj: number }[];
  decisions: Record<string, {
    ticker: string; title: string; forecast_yes: number; breakeven_yes: number;
    gap_cents: number; baseline_pnl: number; vetoes: number[];
  }[]>;
};

export function VetoStudy({ report }: {report: VetoReport}) {
  const [days, setDays] = useState(report.horizon);
  const [threshold, setThreshold] = useState(report.focus);
  const horizons = [...new Set(report.results.map(r => r.horizon))].sort((a,b) => b-a);
  const rows = report.results.filter(r => r.horizon === days);
  const baseline = rows.find(r => r.threshold === null)!;
  const test = rows.find(r => r.threshold === threshold)!;
  const delta = test.ending_equity - baseline.ending_equity;
  const paired = report.comparisons.find(r => r.threshold === threshold && r.horizon === days)!;
  const skipped = report.decisions[days].filter(r => r.vetoes.includes(threshold));
  return (
    <section className="mb-8 space-y-4 border-b border-[var(--border)] pb-6 tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-semibold tracking-tight">When should the model veto a NO trade?</h1>
        <label className="text-sm">Entry
          <select aria-label="Entry" value={days} onChange={e => setDays(Number(e.target.value))}
            className="ml-2 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 py-2">
            {horizons.map(d => <option key={d} value={d}>{d} days before close</option>)}
          </select>
        </label>
      </div>
      <p className="text-sm text-[var(--ink-secondary)]">
        Each {fmtUsd(report.capital, 0)} simulation risks up to 3% per film and assumes up to {report.depth.toLocaleString()} contracts at the quote.
        {" "}Historical depth is unknown. The four strategies below use a separate 100-contract limit.
      </p>
      <div className="grid gap-6 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5 lg:grid-cols-[2fr_3fr]">
        <div>
          <h2 className="text-sm font-semibold">Change in profit at T−{days} with a {threshold}¢ veto</h2>
          <div className={`my-2 text-3xl font-semibold ${delta < 0 ? "text-[var(--negative)]" : "text-[var(--positive)]"}`}>
            {fmtSignedUsd(delta)}
          </div>
          <p className="text-sm">The filter avoided {test.avoided_losses} losses worth {fmtUsd(test.loss_saved)} and missed {test.missed_wins} wins worth {fmtUsd(test.profit_missed)}.</p>
          <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
            These amounts use the original stakes. Each account reinvests its own proceeds, so later stakes can differ.
          </p>
          <dl className="mt-4 space-y-2 border-t border-[var(--border)] pt-3 text-xs">
            <div className="flex justify-between gap-2"><dt>Difference per eligible film</dt><dd>{fmtSignedUsd(paired.mean)}</dd></div>
            <div className="flex justify-between gap-2"><dt>95% interval</dt><dd>{fmtSignedUsd(paired.ci[0])} to {fmtSignedUsd(paired.ci[1])}</dd></div>
            <div className="flex justify-between gap-2"><dt>Raw / adjusted p</dt><dd>{paired.p_raw.toFixed(3)} / {paired.p_adj.toFixed(3)}</dd></div>
          </dl>
          <p className="mt-2 text-xs leading-relaxed text-[var(--ink-secondary)]">
            The interval resamples closing weeks. The two-sided sign-flip test uses Holm adjustment across 20 comparisons.
          </p>
        </div>
        <div className="min-w-0">
          <p className="mb-3 text-sm">
            Choose a cutoff. Skip a trade only if the model’s YES probability exceeds the break-even YES probability by more than {threshold} points. Ties and missing forecasts pass.
          </p>
          <table className="w-full text-right text-[11px] sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="pb-2 text-left">Cutoff</th><th>Wins / trades</th><th>Equity</th><th>Return</th><th>Max DD</th></tr>
            </thead>
            <tbody>{rows.map(r => (
              <tr key={r.threshold ?? "base"} className={`border-t border-[var(--border)] ${r.threshold === threshold ? "bg-[var(--surface-subtle)] font-semibold" : ""}`}>
                <th scope="row" className="py-1 text-left font-medium">
                  {r.threshold === null ? "No veto" :
                    <button type="button" aria-pressed={r.threshold === threshold} onClick={() => setThreshold(r.threshold!)}
                      className="min-w-12 cursor-pointer rounded-md py-2 hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]">
                      {r.threshold}¢
                    </button>}
                </th>
                <td>{r.wins} / {r.n_trades}</td><td>{fmtUsd(r.ending_equity)}</td>
                <td>{(100 * (r.ending_equity / report.capital - 1)).toFixed(2)}%</td>
                <td>{r.max_dd_pct.toFixed(2)}%</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">Skipped trades ({skipped.length})</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full min-w-[610px] text-right text-xs">
            <thead><tr><th className="text-left">Film / contract</th><th>Model YES</th><th>Break-even YES</th><th>Gap</th><th>Original P&amp;L</th></tr></thead>
            <tbody>{skipped.map(t => (
              <tr key={t.ticker} className="border-t border-[var(--border)]">
                <td className="py-2 text-left">{t.title} · {t.ticker}</td>
                <td>{(t.forecast_yes * 100).toFixed(2)}%</td><td>{(t.breakeven_yes * 100).toFixed(2)}%</td>
                <td>{t.gap_cents.toFixed(2)}¢</td><td>{fmtSignedUsd(t.baseline_pnl)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </details>
      <p className="text-xs text-[var(--ink-secondary)]">Exploratory replay · Run {report.run_id}</p>
    </section>
  );
}
