"use client";

import { useState } from "react";
import { fmtSignedUsd, fmtUsd } from "../lib/format";

const names = {
  market: "Market midpoint",
  film: "Film model alone",
  s3_no_film: "Price + drift",
  s3: "S3 with film model",
};
type Model = keyof typeof names;
type Sample = "warm" | "both_warm" | "all" | "cold";
type Evaluation = {
  films: number;
  contracts: number;
  models: Record<Model, { brier: number | null; log_loss: number | null; auc: number | null }>;
};
type Result = {
  strategy: string; films: number; n_trades: number; reduced: number;
  return_pct: number; net_pnl: number; max_dd_pct: number; vs_a2: number; vs_flat: number | null;
};

export type OverlayReport = {
  run_id: string;
  dynamic_run: string;
  capital: number;
  results: Result[];
  controls: Record<string, Result>;
  metrics: Record<Sample, Evaluation> & {
    audit: { selected: { film_cold: number; s3_cold: number; film_training_events: {min: number; median: number; max: number} } };
  };
  brier_gain: {mean: number; ci: number[]};
  comparisons: {strategy: string; control: string; mean: number; ci: number[]; p_adj: number}[];
};

export function OverlayStudy({ report }: {report: OverlayReport}) {
  const [sample, setSample] = useState<Sample>("warm");
  const scores = report.metrics[sample];
  const audit = report.metrics.audit.selected;
  const training = audit.film_training_events;
  const no = report.results.find(r => r.strategy === "S3-NO")!;
  const price = report.controls["S3-price"];
  return (
    <section className="mb-7 space-y-4 border-b border-[var(--border)] pb-6 tabular-nums">
      <h1 className="text-2xl font-semibold tracking-tight">Does the film model improve NO trades?</h1>
      <p className="text-sm text-[var(--ink-secondary)]">
        A2 splits 3% of equity across up to two NO strikes nearest 50¢. Each {fmtUsd(report.capital, 0)} simulation checks daily from T−14 to T−5, pays taker fees and assumes full fills. Historical depth and review counts are unverified.
      </p>
      <div className="grid gap-5 lg:grid-cols-[1.35fr_1fr]">
        <div className="min-w-0 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
          <h2 className="mb-3 font-semibold">Stake size and contract selection</h2>
          <table className="w-full text-right text-[11px] sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="pb-2 text-left">Rule</th><th>Films</th><th>Return</th><th>Max DD</th><th>vs A2</th><th>vs flat</th></tr>
            </thead>
            <tbody>{report.results.map(r => (
              <tr key={r.strategy} className="border-t border-[var(--border)] first:bg-[var(--surface-subtle)] first:font-semibold">
                <th scope="row" className="py-2.5 text-left">{r.strategy}</th>
                <td>{r.films}</td><td>{r.return_pct.toFixed(2)}%</td><td>{r.max_dd_pct.toFixed(2)}%</td>
                <td>{r.strategy === "A2" ? "—" : fmtSignedUsd(r.vs_a2, 0)}</td>
                <td className={r.vs_flat == null ? "" : r.vs_flat > 0 ? "text-[var(--positive)]" : "text-[var(--negative)]"}>
                  {r.vs_flat == null ? "—" : fmtSignedUsd(r.vs_flat, 0)}
                </td>
              </tr>
            ))}</tbody>
          </table>
          <p className="mt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
            Dollar differences compare total profit. Each flat control applies its rule’s average target stake across all films. That average was known only after the replay.
          </p>
        </div>
        <div className="min-w-0 rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4 sm:p-5">
          <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
            <h2 className="font-semibold">Forecast accuracy</h2>
            <select aria-label="Film model training history" value={sample}
              onChange={e => setSample(e.target.value as Sample)}
              className="cursor-pointer rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2 text-xs">
              <option value="warm">Film model trained</option>
              <option value="both_warm">Film and S3 trained</option>
              <option value="cold">Cold starts</option>
              <option value="all">All A2 trades</option>
            </select>
          </div>
          <p className="mb-3 text-xs text-[var(--ink-secondary)]">
            {scores.contracts} A2 contracts across {scores.films} equally weighted films. Lower Brier score is better.
          </p>
          <table className="w-full text-right text-xs sm:text-sm">
            <thead className="text-[var(--ink-secondary)]">
              <tr><th className="pb-2 text-left">Forecast</th><th>Brier</th><th>Log loss</th><th>AUC</th></tr>
            </thead>
            <tbody>{(Object.keys(names) as Model[]).map(key => {
              const score = scores.models[key];
              return <tr key={key} className="border-t border-[var(--border)]">
                <th className="py-2.5 text-left font-medium">{names[key]}</th>
                <td className="font-semibold">{score?.brier?.toFixed(4) ?? "—"}</td>
                <td>{score?.log_loss?.toFixed(3) ?? "—"}</td>
                <td>{score?.auc?.toFixed(3) ?? "—"}</td>
              </tr>;
            })}</tbody>
          </table>
          <p className="mt-3 text-xs leading-relaxed text-[var(--ink-secondary)]">
            The film estimate blends CatBoost and Ridge. Price + drift recalibrates market odds without that estimate.
            {price && <> Adding the film estimate changed S3-NO profit by {fmtSignedUsd(no.net_pnl - price.net_pnl)} across the full replay.</>}
          </p>
        </div>
      </div>
      <div className="grid gap-3 text-sm text-[var(--ink-secondary)] md:grid-cols-2">
        <p>
          <strong className="text-[var(--ink)]">Same A2 contracts.</strong> When the film model puts YES more than 20 points above break-even, Light keeps 75% of that strike’s stake and Half keeps 50%. Steps keeps 75% above 10 points and 50% above 30. Cold starts keep the full stake.
        </p>
        <p>
          <strong className="text-[var(--ink)]">New selection.</strong> S3-2 ranks either side by expected return after fees. S3-NO excludes YES before ranking. Both require 3¢ of edge and share a 3% film limit across up to two strikes.
        </p>
      </div>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">Training history and forecast uncertainty</summary>
        <div className="mt-2 space-y-2 text-sm text-[var(--ink-secondary)]">
          <p>
            The model trained on prior settlements at the same horizon. Training sets ranged from {training.min} to {training.max} films
            {" "}(median {training.median}). S3 calibrated on earlier T−7 contracts.
            {" "}{audit.film_cold} films used the fallback forecast and {audit.s3_cold} used default calibration.
          </p>
          <p>
            On films with a trained forecast, the Brier score for price + drift minus full S3 was {report.brier_gain.mean.toFixed(4)}
            {" "}(95% interval {report.brier_gain.ci[0].toFixed(4)} to {report.brier_gain.ci[1].toFixed(4)}).
            Positive values favor S3. This is a historical comparison.
          </p>
        </div>
      </details>
      <details>
        <summary className="cursor-pointer text-sm font-semibold">Profit differences per eligible film</summary>
        <p className="my-2 text-xs text-[var(--ink-secondary)]">
          Skipped films contribute zero. The intervals resample closing weeks. The sign-flip test uses Holm adjustment over nine comparisons.
        </p>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[520px] text-right text-xs">
            <thead><tr><th className="text-left">Comparison</th><th>Mean</th><th>95% interval</th><th>Adjusted p</th></tr></thead>
            <tbody>{report.comparisons.map(c => (
              <tr key={c.strategy + c.control} className="border-t border-[var(--border)]">
                <th scope="row" className="py-2 text-left">{c.strategy} minus {c.control === "S3-price" ? "price + drift" : c.control.replace("Flat", "flat ")}</th>
                <td>{fmtSignedUsd(c.mean)}</td><td>{fmtSignedUsd(c.ci[0])} to {fmtSignedUsd(c.ci[1])}</td>
                <td>{c.p_adj.toFixed(3)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
        <p className="mt-2 text-xs text-[var(--ink-secondary)]">A2 comparison · Run {report.run_id}</p>
      </details>
    </section>
  );
}
