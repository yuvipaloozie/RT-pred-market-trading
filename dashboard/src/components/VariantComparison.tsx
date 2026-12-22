"use client";

import { useState } from "react";
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmtSignedUsd, fmtUsd } from "../lib/format";

const models = ["A", "B", "C", "D"] as const;
type Model = typeof models[number];
const names = { A: "Filtered NO", B: "Calibrated NO", C: "A with veto", D: "B with veto" };
const colors = {
  A: "var(--ink)", B: "var(--positive)", C: "var(--warning)", D: "var(--variant-blue)",
};

type Outcome = {
  strategy: Model;
  horizon: number;
  n_trades: number;
  wins: number;
  opportunities: number;
  ending_equity: number;
  return_pct: number;
  max_dd_pct: number;
  avoided_losses: number;
  missed_wins: number;
  loss_saved: number;
  profit_missed: number;
  net_pnl: number;
};

export type VariantReport = {
  run_id: string;
  capital: number;
  horizon: number;
  results: Outcome[];
  assumption: string;
  trades: Record<string, { label_ts: number; equity: number }[]>;
};

// A flat segment carries settled equity across another account's settlement.
function paths(report: VariantReport, days: number) {
  const events = models.flatMap(model =>
    report.trades[days + "-" + model].map(t => ({ model, time: t.label_ts, equity: t.equity }))
  ).sort((a, b) => a.time - b.time);
  if (!events.length) return [];
  const equity = { A: report.capital, B: report.capital, C: report.capital, D: report.capital };
  const points = [{ time: events[0].time - 86400, ...equity }];
  events.forEach((e, i) => {
    equity[e.model] = e.equity;
    if (events[i + 1]?.time !== e.time) points.push({ time: e.time, ...equity });
  });
  return points;
}

const day = (ts: number) => new Date(ts * 1000).toISOString().slice(0, 10);

export function VariantComparison({ report }: { report: VariantReport }) {
  const [days, setDays] = useState(report.horizon);
  const [highlight, setHighlight] = useState<Model | null>(null);
  const horizons = [...new Set(report.results.map(r => r.horizon))].sort((a, b) => b - a);
  const rows = models.map(m => report.results.find(r => r.horizon === days && r.strategy === m)!);
  const series = paths(report, days);
  const metrics: [string, (r: Outcome) => string][] = [
    ["Return", r => r.return_pct.toFixed(2) + "%"],
    ["Net profit", r => fmtSignedUsd(r.net_pnl)],
    ["Ending equity", r => fmtUsd(r.ending_equity)],
    ["Trades / films", r => r.n_trades + " / " + r.opportunities],
    ["Wins / losses", r => r.wins + " / " + (r.n_trades - r.wins)],
    ["Max drawdown", r => r.max_dd_pct.toFixed(2) + "%"],
  ];

  return (
    <section aria-label="Four NO strategies" className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Four NO strategies</h1>
          <p className="mt-1 text-sm text-[var(--ink-secondary)]">
            Each simulation starts with {fmtUsd(report.capital, 0)} and enters {days} days before close.
          </p>
        </div>
        <div role="group" aria-label="Days before close" className="flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-1">
          {horizons.map(h => (
            <button key={h} type="button" onClick={() => setDays(h)} aria-pressed={h === days}
              className="cursor-pointer rounded-md px-4 py-2 text-sm font-medium hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]">
              T−{h}
            </button>
          ))}
        </div>
      </div>
      <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
        <div className="grid gap-6 xl:grid-cols-[1fr_1.25fr]">
          <div className="min-w-0">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-sm font-semibold">Settled equity</h2>
              <div className="flex gap-1" role="group" aria-label="Highlight strategy">
                {models.map(m => (
                  <button type="button" key={m} onClick={() => setHighlight(highlight === m ? null : m)}
                    aria-pressed={highlight === m} aria-label={"Highlight " + m}
                    className="flex cursor-pointer items-center gap-1 rounded px-2 py-1.5 text-xs font-semibold hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--surface-subtle)]">
                    <span style={{ background: colors[m] }} className="h-0.5 w-3" /> {m}
                  </button>
                ))}
              </div>
            </div>
            <div className="mt-3 h-48 sm:h-60">
              {!series.length ? <p>No fills at this horizon.</p> :
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={series} margin={{ top: 8, right: 8, left: -6, bottom: 0 }}>
                    <CartesianGrid vertical={false} stroke="var(--chart-grid)" />
                    <XAxis dataKey="time" type="number" domain={["dataMin", "dataMax"]} tickFormatter={t => day(t).slice(0, 7)}
                      tick={{ fontSize: 11, fill: "var(--ink-secondary)" }} tickLine={false} axisLine={false} minTickGap={28} />
                    <YAxis domain={["auto", "auto"]} tickFormatter={v => fmtUsd(v, 0)}
                      tick={{ fontSize: 11, fill: "var(--ink-secondary)" }} tickLine={false} axisLine={false} />
                    <ReferenceLine y={report.capital} stroke="var(--ink-muted)" strokeDasharray="3 4" />
                    <Tooltip labelFormatter={v => day(Number(v))} formatter={v => fmtUsd(Number(v))}
                      contentStyle={{ background: "var(--surface)", borderColor: "var(--border)", borderRadius: 8, fontSize: 12 }} />
                    {models.map(m => <Line key={m} dataKey={m} type="stepAfter" stroke={colors[m]} dot={false}
                      strokeWidth={highlight === m ? 3 : 2} strokeOpacity={highlight && highlight !== m ? 0.12 : 1}
                      isAnimationActive={false} />)}
                  </LineChart>
                </ResponsiveContainer>}
            </div>
          </div>
          <div className="min-w-0 overflow-x-auto">
            <table className="h-full w-full text-right text-[11px] tabular-nums sm:text-sm">
              <thead>
                <tr><th className="text-left sm:pr-3">T−{days}</th>
                  {models.map(m => <th key={m} scope="col" className="pb-2 align-top sm:px-2">
                    <span style={{ color: colors[m] }}>{m}</span>
                    <span className="hidden whitespace-nowrap text-xs font-normal text-[var(--ink-secondary)] sm:block">{names[m]}</span>
                    <span className="block font-normal text-[var(--ink-secondary)] sm:hidden">
                      {{ A: "Filter", B: "Calib.", C: "A + veto", D: "B + veto" }[m]}
                    </span>
                  </th>)}
                </tr>
              </thead>
              <tbody>{metrics.map(([label, value]) =>
                <tr key={label} className="border-t border-[var(--border)] first:bg-[var(--surface-subtle)] first:font-semibold">
                  <th className="py-2 pr-1 text-left font-medium sm:whitespace-nowrap sm:pr-2">{label}</th>
                  {rows.map(r => <td className="whitespace-nowrap py-2 pl-1 sm:px-2" key={r.strategy}>
                    <span className="hidden sm:inline">{value(r)}</span>
                    <span className="sm:hidden">{label === "Net profit" ? fmtSignedUsd(r.net_pnl, 0) :
                      label === "Ending equity" ? fmtUsd(r.ending_equity, 0) : value(r)}</span>
                  </td>)}
                </tr>)}</tbody>
            </table>
          </div>
        </div>
        <div className="mt-4 border-t border-[var(--border)] pt-4">
          <h2 className="font-semibold">What did the veto change?</h2>
          <p className="mt-1 text-sm text-[var(--ink-secondary)]">
            B requires at least 3¢ of net edge from market calibration. C and D skip the original trade when the fundamental model values NO below its cost including fees. Without a forecast, the original decision stands.
          </p>
          <div className="mt-3 grid gap-3 sm:grid-cols-2">
            {[0, 1].map(i => {
              const base = rows[i], veto = rows[i + 2];
              return <p key={base.strategy} className="text-sm tabular-nums">
                <strong>{veto.strategy} vs {base.strategy} &nbsp; {fmtSignedUsd(veto.net_pnl - base.net_pnl)}</strong>
                <span className="mt-1 block text-xs text-[var(--ink-secondary)]">
                  Losses avoided {veto.avoided_losses} ({fmtUsd(veto.loss_saved)}) · Wins missed {veto.missed_wins} ({fmtUsd(veto.profit_missed)})
                </span>
              </p>;
            })}
          </div>
        </div>
      </div>
      <p className="text-xs leading-relaxed text-[var(--ink-secondary)]">{report.assumption} · Run {report.run_id}</p>
    </section>
  );
}
