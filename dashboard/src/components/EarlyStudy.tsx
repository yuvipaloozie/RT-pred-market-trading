"use client";

import { fmtSignedUsd, fmtUsd } from "../lib/format";

const forecasts = { market: "Market midpoint", Price: "Price only", T30: "Price + T30", T21: "Price + T21" };
type Model = keyof typeof forecasts;
type Strategy = "A2" | "S3-NO" | Exclude<Model, "market">;
type Performance = {
  strategy: Strategy; films: number; n_trades: number; net_pnl: number;
  return_pct: number; max_dd_pct: number; warmup?: number;
};
export type EarlyReport = {
  run_id: string;
  capital: number;
  opportunities: number;
  scans: number;
  results: Performance[];
  comparisons: {strategy: Strategy; control: Strategy; mean: number; ci: number[]; p_adj: number}[];
  coverage: Record<"21" | "30", {films: number; scans: number}>;
  metrics: {films: number; contracts: number; models: Record<Model, {brier: number; log_loss: number; bias: number}>};
};

export function EarlyStudy({ report }: {report: EarlyReport}) {
  const { results, metrics, coverage } = report;
  const get = (id: Strategy) => results.find(r => r.strategy === id)!;
  const price = get("Price");
  return (
    <section className="space-y-5 tabular-nums">
      <h1 className="text-2xl font-semibold tracking-tight">Can early film information spot overpriced YES contracts?</h1>
      <p className="max-w-5xl text-sm leading-relaxed text-[var(--ink-secondary)]">
        If YES costs more than its estimated chance of paying $1, buying NO may be profitable.
        Once trained, the model buys NO only when it expects at least 3¢ per contract after crossing the spread and paying fees.
        Each simulation starts with {fmtUsd(report.capital, 0)} and assumes full fills at the quoted price.
      </p>
      <div className="grid gap-5 lg:grid-cols-[1.35fr_1fr]">
        <div className="min-w-0 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
          <h2 className="mb-2 font-semibold">Trading results after fees</h2>
          <table className="w-full text-right text-xs sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="py-2 text-left">Rule</th><th>Films</th><th>Net profit</th><th>Return</th><th>Max drop</th></tr>
            </thead>
            <tbody>{results.map(r => (
              <tr key={r.strategy} className="border-t border-[var(--border)]">
                <th scope="row" className="py-2.5 text-left">{r.strategy}</th>
                <td>{r.films}</td><td>{fmtSignedUsd(r.net_pnl)}</td>
                <td>{r.return_pct.toFixed(2)}%</td><td>{r.max_dd_pct.toFixed(2)}%</td>
              </tr>
            ))}</tbody>
          </table>
          <p className="mt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
            The replay checks {report.opportunities} films daily from 14 to 5 days before close. It uses the first qualifying quote.
            Max drop measures the largest fall from a previous account high.
          </p>
        </div>
        <div className="min-w-0 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
          <h2 className="mb-2 font-semibold">What did the film data add?</h2>
          <table className="w-full text-right text-xs sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="py-2 text-left">Profit change</th><th>T30</th><th>T21</th></tr>
            </thead>
            <tbody>{[price, get("A2"), get("S3-NO")].map(base => (
              <tr key={base.strategy} className="border-t border-[var(--border)] first:bg-[var(--surface-subtle)]">
                <th scope="row" className="py-2.5 text-left font-medium">vs {base.strategy}</th>
                {[get("T30"), get("T21")].map(r => <td key={r.strategy} className={r.net_pnl < base.net_pnl ?
                  "text-[var(--negative)]" : "text-[var(--positive)]"}>{fmtSignedUsd(r.net_pnl - base.net_pnl)}</td>)}
              </tr>
            ))}</tbody>
          </table>
          <p className="mt-3 text-sm leading-relaxed text-[var(--ink-secondary)]">
            Compare T30 and T21 with Price to isolate the value of film information. T30 uses Wikipedia records available 30 days before market close. T21 uses records available 21 days before close.
          </p>
        </div>
      </div>
      <div className="grid gap-4 text-sm leading-relaxed text-[var(--ink-secondary)] md:grid-cols-2">
        <p><strong className="text-[var(--ink)]">A2 and S3-NO.</strong> A2 divides 3% of equity between up to two NO contracts nearest 50¢. S3-NO ranks eligible NO contracts by expected return and sizes them by estimated edge.</p>
        <p><strong className="text-[var(--ink)]">Price, T30 and T21.</strong> These rules screen A2 candidates for overpriced YES quotes. Price uses only the midpoint. Until 20 earlier films have settled, all three follow A2 without the screen.</p>
      </div>
      <details className="border-t border-[var(--border)] pt-4">
        <summary className="cursor-pointer font-semibold">Forecast accuracy and data coverage</summary>
        <p className="my-3 text-sm text-[var(--ink-secondary)]">
          The comparison uses the same {metrics.contracts} A2 contracts from {metrics.films} films after training began. Each film has equal weight.
          Lower Brier scores and log loss mean better forecasts. Positive bias means the model overestimated YES.
        </p>
        <table className="w-full max-w-2xl text-right text-xs sm:text-sm">
          <thead><tr><th className="text-left">Forecast</th><th>Brier</th><th>Log loss</th><th>YES bias</th></tr></thead>
          <tbody>{(Object.keys(forecasts) as Model[]).map(key => {
            const score = metrics.models[key];
            return <tr key={key} className="border-t border-[var(--border)]">
              <th className="py-2 text-left font-medium">{forecasts[key]}</th><td>{score.brier.toFixed(4)}</td>
              <td>{score.log_loss.toFixed(3)}</td><td>{(100 * score.bias).toFixed(1)} pts</td>
            </tr>;
          })}</tbody>
        </table>
        <div className="my-3 text-sm text-[var(--ink-secondary)]">
          {(["30", "21"] as const).map(d => <p key={d}>
            T{d} records covered {coverage[d].films} of {report.opportunities} films and {coverage[d].scans} of {report.scans} film scans.
          </p>)}
          <p>Missing film features use their training averages. The ridge regression estimates the difference between the YES midpoint and the eventual payout.</p>
        </div>
      </details>
      <details>
        <summary className="cursor-pointer font-semibold">Profit differences per eligible film</summary>
        <p className="my-3 text-sm text-[var(--ink-secondary)]">
          Skipped films contribute zero. The intervals group films by closing week. Adjusted p-values account for the comparisons below.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[490px] text-right text-xs sm:text-sm">
            <thead><tr><th className="text-left">Comparison</th><th>Mean</th><th>95% interval</th><th>Adjusted p</th></tr></thead>
            <tbody>{report.comparisons.map(c => <tr key={c.strategy + c.control} className="border-t border-[var(--border)]">
              <th className="py-2 text-left font-medium">{c.strategy} minus {c.control}</th><td>{fmtSignedUsd(c.mean)}</td>
              <td>{fmtSignedUsd(c.ci[0])} to {fmtSignedUsd(c.ci[1])}</td><td>{c.p_adj.toFixed(3)}</td>
            </tr>)}</tbody>
          </table>
        </div>
      </details>
      <p className="text-xs text-[var(--ink-secondary)]">Historical simulation · Order-book depth and review counts at entry are unverified · Run {report.run_id}</p>
    </section>
  );
}
