"use client";

import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmtCents, fmtSignedUsd, fmtUsd } from "../lib/format";

const strategies = ["A1", "A2", "S3-1", "S3-2", "S3-L"] as const;
type Strategy = typeof strategies[number];
const descriptions: Record<Strategy, string> = {
  A1: "Buy the NO contract nearest 50¢ with 3% of equity.",
  A2: "Split 3% equally between the two NO contracts nearest 50¢.",
  "S3-1": "Take the highest expected return on either side. Risk up to 3%.",
  "S3-2": "Take the top two strikes. Divide a 3% film limit in proportion to Kelly stakes.",
  "S3-L": "Stress test only. Allow each strike up to 3%, or 6% per film.",
};

type Ticket = {
  title: string; ticker: string; side: string; horizon_days: number;
  entry_ts: number; label_ts: number; price: number; qty: number;
  stake: number; pnl: number; equity: number;
};

type ReplayResult = {
  strategy: Strategy; films: number; n_trades: number; film_wins: number;
  ending_equity: number; return_pct: number; max_dd_pct: number;
  dual_films: number; yes_count: number; no_count: number; peak_locked: number;
};

type Coverage = {
  basis: string; before_run: string; before_films: number; after_films: number;
  before_results: ReplayResult[]; note: string;
  months: {
    month: string; markets: number; events: number; before: number; after: number; entered: number; quoted: number;
  }[];
};

export type DynamicReport = {
  capital: number;
  run_id: string;
  opportunities: number;
  trades: Record<Strategy, Ticket[]>;
  sensitivity: Record<Strategy, Record<"slip1" | "t7", { net_pnl: number }>>;
  results: ReplayResult[];
  coverage?: Coverage;
  comparisons: {
    strategy: Strategy; control: Strategy; mean: number; ci: number[]; p_adj: number;
  }[];
};

const date = (ts: number) => new Date(ts * 1000).toISOString().slice(0, 10);
const signed = (n: number) => (n > 0 ? "+" : "") + n;

function CoverageAudit({ audit, current, id }: { audit: Coverage; current: ReplayResult; id: string }) {
  const prior = audit.before_results.find(r => r.strategy === current.strategy)!;
  const total = audit.months.reduce((sum, m) => ({
    events: sum.events + m.events, before: sum.before + m.before, after: sum.after + m.after,
    entered: sum.entered + m.entered,
  }), { events: 0, before: 0, after: 0, entered: 0 });
  return (
    <section aria-label="Settlement coverage" className="space-y-2 text-sm">
      <h2 className="font-semibold">January–September 2026 coverage</h2>
      <p>
        {total.events} settled events · {total.before} films in the earlier replay · {total.after} in the current replay · {total.entered} traded by S3-2
      </p>
      <p className="text-[var(--ink-secondary)]">{audit.note}</p>
      <p className="text-xs leading-relaxed">
        <strong>Full sample</strong> · {audit.before_films} → {audit.after_films} films ({signed(audit.after_films - audit.before_films)}).
        {" "}{current.strategy} traded {prior.films} → {current.films} films ({signed(current.films - prior.films)}).
        {" "}Ending equity {fmtUsd(prior.ending_equity)} → {fmtUsd(current.ending_equity)} ({fmtSignedUsd(current.ending_equity - prior.ending_equity)}).
      </p>
      <details className="pt-1">
        <summary className="cursor-pointer font-semibold">Monthly counts · {audit.basis}</summary>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full min-w-[730px] text-right text-xs">
            <thead><tr>
              <th className="text-left">Month</th><th>Contracts</th><th>Events</th>
              <th>No usable data</th><th>Festival exclusions</th><th>Prior films</th>
              <th>Current films</th><th>Change</th><th>No entry</th><th>S3-2 films</th>
            </tr></thead>
            <tbody>{audit.months.map(m => (
              <tr key={m.month} className="border-t border-[var(--border)]">
                <th className="py-2 text-left">{m.month}</th><td>{m.markets}</td><td>{m.events}</td>
                <td>{m.events - m.quoted}</td><td>{m.quoted - m.after}</td>
                <td>{m.before}</td><td>{m.after}</td><td>{signed(m.after - m.before)}</td>
                <td>{m.after - m.entered}</td><td>{m.entered}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="mt-2 break-words text-xs text-[var(--ink-secondary)]">
          No entry means the film reached the replay but S3-2 placed no order. Counts use settlement month, even when a film traded earlier. Prior run {audit.before_run} · Current run {id}
        </p>
      </details>
    </section>
  );
}

export function DynamicStudy({ report }: { report: DynamicReport }) {
  const [active, setActive] = useState<Strategy>("S3-2");
  const result = report.results.find(r => r.strategy === active)!;
  const sensitivity = report.sensitivity[active];
  const trades = report.trades[active];
  const curve = trades.filter((t, i) => trades[i + 1]?.label_ts !== t.label_ts)
    .map(t => ({ time: t.label_ts, value: t.equity }));
  if (trades.length) curve.unshift({ time: Math.min(...trades.map(t => t.entry_ts)), value: report.capital });
  return (
    <section className="mb-7 space-y-4 border-b border-[var(--border)] pb-6 tabular-nums">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="text-2xl font-semibold tracking-tight">S3 daily entry replay</h1>
      </div>
      <p className="text-sm text-[var(--ink-secondary)]">
        Each {fmtUsd(report.capital, 0)} account checks available daily quotes for {report.opportunities} films from T−14 through T−5 and enters at the first eligible quote.
        This reconstruction uses limited historical features and lacks dated review checks. It assumes full fills at the quote and charges taker fees.
      </p>
      <div className="grid gap-6 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5 xl:grid-cols-[1fr_1.2fr]">
        <div className="min-w-0">
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <h2 className="text-sm text-[var(--ink-secondary)]">{active} settled equity</h2>
              <div className="text-3xl font-semibold tracking-tight">{fmtUsd(result.ending_equity)}</div>
            </div>
            <div className="text-xs text-[var(--ink-secondary)]">Peak capital in use {fmtUsd(result.peak_locked)}</div>
          </div>
          <div className="mt-3 h-44">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curve} margin={{ top: 5, left: -5, right: 6 }}>
                <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
                <XAxis dataKey="time" type="number" domain={["dataMin","dataMax"]} tickFormatter={t => date(t).slice(0,7)}
                  minTickGap={14} tickLine={false} axisLine={false} tick={{ fontSize: 11, fill: "var(--ink-secondary)" }} />
                <YAxis domain={["auto","auto"]} tickFormatter={v => fmtUsd(v, 0)} tickLine={false} axisLine={false}
                  tick={{ fontSize: 11, fill: "var(--ink-secondary)" }} />
                <ReferenceLine y={report.capital} stroke="var(--ink-muted)" strokeDasharray="3 4" />
                <Tooltip labelFormatter={v => date(Number(v))} formatter={v => [fmtUsd(Number(v)),active]}
                  contentStyle={{ background: "var(--surface)", borderColor: "var(--border)", fontSize: 12 }} />
                <Line dataKey="value" type="stepAfter" stroke="var(--positive)" strokeWidth={2} dot={false} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="text-xs text-[var(--ink-secondary)]">
            {result.n_trades} tickets · {result.yes_count} YES · {result.no_count} NO · {result.dual_films} films with two strikes
          </p>
          <p className="mt-2 text-xs text-[var(--ink-secondary)]">
            Net profit with 1¢ slippage {fmtSignedUsd(sensitivity.slip1.net_pnl)} · T−7 only {fmtSignedUsd(sensitivity.t7.net_pnl)}
          </p>
        </div>
        <div>
          <table className="w-full text-right text-[11px] sm:text-sm">
            <caption className="mb-2 text-left text-sm font-semibold">Select a strategy to inspect its trades</caption>
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="pb-2 text-left">Strategy</th><th>Wins / films</th><th>Equity</th><th>Return</th><th>Max DD</th></tr>
            </thead>
            <tbody>{report.results.map(r => (
              <tr key={r.strategy} className={`border-t border-[var(--border)] ${r.strategy === active ? "bg-[var(--surface-subtle)] font-semibold" : ""}`}>
                <th scope="row" className="py-1 text-left">
                  <button type="button" aria-pressed={r.strategy === active} onClick={() => setActive(r.strategy)}
                    className="min-w-12 cursor-pointer rounded-md py-2 hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]">
                    {r.strategy}
                  </button>
                </th>
                <td>{r.film_wins} / {r.films}</td><td>{fmtUsd(r.ending_equity)}</td>
                <td>{r.return_pct.toFixed(2)}%</td><td>{r.max_dd_pct.toFixed(2)}%</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </div>
      {report.coverage && <CoverageAudit audit={report.coverage} current={result} id={report.run_id} />}
      <h2 className="font-semibold">Strategy key</h2>
      <dl className="grid gap-x-6 gap-y-2 text-sm md:grid-cols-2">
        {strategies.map(name => <div key={name} className="flex gap-2">
          <dt className="min-w-12 font-semibold">{name}</dt>
          <dd className="text-[var(--ink-secondary)]">{descriptions[name]}</dd>
        </div>)}
      </dl>
      <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">
        All strategies require prices from 35¢ to 92¢ and spreads up to 6¢. S3 requires at least 3¢ of net edge and uses 15% of Kelly.
        Two-strike rules take one when only one qualifies. These settings apply only to this replay.
      </p>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">Paired profit differences per eligible film</summary>
        <p className="mt-2 text-xs text-[var(--ink-secondary)]">
          Skipped films contribute zero. Intervals resample closing weeks. The weekly sign-flip test adjusts for five comparisons.
        </p>
        <div className="mt-2 overflow-x-auto">
          <table className="w-full min-w-[460px] text-right text-xs">
            <thead><tr><th className="text-left">Comparison</th><th>Mean</th><th>95% interval</th><th>Adjusted p</th></tr></thead>
            <tbody>{report.comparisons.map(c => (
              <tr key={c.strategy + c.control} className="border-t border-[var(--border)]">
                <th className="py-2 text-left">{c.strategy} minus {c.control}</th>
                <td>{fmtSignedUsd(c.mean)}</td><td>{fmtSignedUsd(c.ci[0])} to {fmtSignedUsd(c.ci[1])}</td>
                <td>{c.p_adj.toFixed(3)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      </details>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">{active} trade ledger ({trades.length})</summary>
        <div className="mt-2 max-h-80 overflow-auto">
          <table className="w-full min-w-[670px] text-right text-xs">
            <thead className="sticky top-0 bg-[var(--canvas)]">
              <tr><th className="text-left">Film / contract</th><th>Entry</th><th>Side</th><th>Price</th><th>Qty</th><th>Stake</th><th>Profit</th></tr>
            </thead>
            <tbody>{trades.map(t => <tr key={t.ticker} className="border-t border-[var(--border)]">
              <td className="py-2 text-left">{t.title} · {t.ticker}</td>
              <td>{date(t.entry_ts)} · T−{t.horizon_days}</td><td>{t.side}</td>
              <td>{fmtCents(t.price)}</td><td>{t.qty}</td><td>{fmtUsd(t.stake)}</td><td>{fmtSignedUsd(t.pnl)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>
      <p className="text-xs text-[var(--ink-secondary)]">Historical S3-Pure approximation · Run {report.run_id}</p>
    </section>
  );
}
