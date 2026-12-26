"use client";

import { useState } from "react";
import { fmtSignedUsd, fmtUsd } from "../lib/format";
import { Grid } from "./Tearsheets";

const strategies = ["A2", "S3-NO", "S3-2"] as const;
type Strategy = typeof strategies[number];
type Option = { id: string; label: string };
type Row = {
  strategy: Strategy; rule: string; scenario: string;
  net_pnl: number; delta: number; return_pct: number; sharpe: number; max_dd_pct: number;
  mean_days: number; exit_legs: number; winners_sold: number; exit_fees: number;
  capital_days: number; contracts: number; triggered: number; exit_qty: number;
};
type Diagnostic = {
  strategy: Strategy; rule: string; ci95: number[]; mean_delta: number; p_holm: number;
  early_delta: number; late_delta: number; drop_top3_delta: number;
  early_films: number; late_films: number; placebo_mean: number; placebo_actual: number; placebo_p_holm: number;
};
export type ExitReport = {
  capital: number; run_id: string; rules: Option[]; scenarios: Option[];
  rows: Row[]; diagnostics: Diagnostic[]; split_date: string;
};

const families = [
  { label: "Stop loss", matches: /^stop/, note: "Sell after the bid falls this many cents below the entry price." },
  { label: "Loss %", matches: /^relative/, note: "Measure the loss from the price paid for each contract." },
  { label: "Take profit", matches: /^profit/, note: "Sell after the bid rises this many cents above entry." },
  { label: "High bid", matches: /^high/, note: "Sell when the bid reaches a target price, regardless of entry." },
  { label: "Trailing", matches: /^trail/, note: "Measure the decline from the highest bid seen, starting at the entry price." },
  { label: "Time", matches: /^time/, note: "Take the first positive bid in the final days before close." },
  { label: "Model EV", matches: /^(ev|refresh)$/, note: "Sell when the bid after fees reaches the model’s fair value. Even A2 uses the forecast here. Updated estimates stop at T−5." },
  { label: "Partial & film", matches: /^(partial|film)/, note: "Sell half after a 20¢ gain, or sell the entire film when one strike falls 30¢." },
];

const name = (s: Strategy) => s === "S3-2" ? "S3 YES + NO" : s;
const pct = (v: number) => v == null ? "—" : v.toFixed(2) + "%";
const fixed = (v: number) => v == null ? "—" : v.toFixed(2);
const panel = "min-w-0 rounded-lg bg-[var(--surface)] p-3 sm:p-5";
const hint = "mt-2 text-[13px] leading-relaxed text-[var(--ink-secondary)]";
const title = "text-base font-medium";
const option = "rounded-md px-2.5 py-2 text-[13px] hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]";

function DeltaChart({ options, selected, onChange }: {
  options: (Option & {delta: number})[]; selected: string; onChange: (id: string) => void;
}) {
  const bound = Math.max(1, ...options.map(x => Math.abs(x.delta)));
  return <div role="group" aria-label="Profit change against settlement" className="mt-3 space-y-1">
    {options.map(({ id, label, delta }) =>
      <button key={id} type="button" aria-pressed={selected === id} onClick={() => onChange(id)}
        className="grid min-h-10 w-full grid-cols-[32%_1fr_auto] items-center gap-2 rounded-md px-2 text-left text-xs hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--surface-subtle)] aria-pressed:font-semibold sm:text-sm">
        <span>{label}</span>
        <span className="relative h-8" aria-hidden="true">
          <span className="absolute left-1/2 h-full w-px bg-[var(--border-strong)]"/>
          <span className="absolute top-2 h-4 rounded-sm" style={{
            width: Math.abs(delta) * 50 / bound + "%",
            background: delta < 0 ? "var(--negative)" : "var(--positive)",
            [delta < 0 ? "right" : "left"]: "50%",
          }}/>
        </span>
        <span className="w-[7em] text-right">{fmtSignedUsd(delta)}</span>
      </button>)}
  </div>;
}

function Evidence({diagnostic, split}: {diagnostic: Diagnostic; split: string}) {
  const d = diagnostic;
  return <section className={panel}>
    <h2 className={title}>Did the difference persist?</h2>
    <Grid headers={["Recycled capital", "Change vs hold"]} rows={[
      [`Before ${split} · ${d.early_films} films`, fmtSignedUsd(d.early_delta)],
      [`From ${split} · ${d.late_films} films`, fmtSignedUsd(d.late_delta)],
      ["Excluding top 3 gains", fmtSignedUsd(d.drop_top3_delta)],
      ["Mean per film", fmtSignedUsd(d.mean_delta)],
      ["95% range per film", d.ci95.map(x => fmtSignedUsd(x)).join(" to ")],
      ["Adjusted p-value", d.p_holm?.toFixed(4) ?? "—"],
    ]}/>
    <p className={hint}>We resample 28-day blocks and adjust the tests for comparing multiple exits. Both periods were used in research.</p>
  </section>;
}

export function ExitStudy({report}: {report: ExitReport}) {
  const [strategy, setStrategy] = useState<Strategy>("A2");
  const [rule, setRule] = useState("stop30");
  const family = families.find(f => f.matches.test(rule))!;
  const rules = report.rules.filter(r => family.matches.test(r.id));
  const label = rules.find(r => r.id === rule)!.label;
  const book = report.rows.filter(x => x.strategy === strategy);
  const hold = book.find(x => x.rule === "hold" && x.scenario === "base")!;
  const test = book.filter(x => x.rule === rule);
  const base = test.find(x => x.scenario === "base")!;
  const frozen = test.find(x => x.scenario === "frozen")!;
  const diagnostics = report.diagnostics.find(d => d.rule === rule && d.strategy === strategy);
  const chart = rules.map(r => ({
    ...r, delta: book.find(x => x.rule === r.id && x.scenario === "base")!.delta,
  }));
  const metrics = (label: string, x: Row) => [
    label, fmtUsd(report.capital+x.net_pnl), pct(x.return_pct), fixed(x.sharpe), pct(x.max_dd_pct),
    fixed(x.mean_days), fmtUsd(x.capital_days, 0),
  ];

  return <div className="grid min-w-0 gap-3 tabular-nums">
    <div className="record-head">
      <h1>Early exits</h1>
      <span className="text-[13px] text-[var(--ink-secondary)]">{fmtUsd(report.capital,0)} each · Same entry signals · Daily marks</span>
    </div>

    <div className="flex flex-wrap gap-1" role="group" aria-label="Exit rule">
      {families.map(f => {
        const first = report.rules.find(r => f.matches.test(r.id));
        return first && <button type="button" className={option} key={f.label}
          aria-pressed={f===family} onClick={() => setRule(f===family ? rule : first.id)}>{f.label}</button>;
      })}
    </div>
    <h2 className={title} aria-live="polite">{label} vs hold · Recycled capital</h2>
    <div className="grid grid-cols-3 gap-1.5 sm:gap-3" role="group" aria-label="Exit comparison strategy">
      {strategies.map(s => {
        const x = report.rows.find(r => r.strategy === s && r.scenario === "base" && r.rule === rule)!;
        return <button key={s} type="button" aria-pressed={s===strategy} onClick={() => setStrategy(s)}
          className="min-w-0 rounded-lg bg-[var(--surface)] p-2 text-left text-xs hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--lime)] aria-pressed:text-[#091606] sm:p-4 sm:text-sm">
          <span className="font-medium">{name(s)}</span>
          <span className="my-1 block text-base font-semibold sm:text-2xl">{pct(x.return_pct)}</span>
          <span className="block">{fmtSignedUsd(x.delta,0)} vs hold</span>
          <span className="mt-1 hidden sm:block">Sharpe {fixed(x.sharpe)} · Drawdown {pct(x.max_dd_pct)}</span>
        </button>;
      })}
    </div>

    <div className="grid min-w-0 gap-3 xl:grid-cols-[1.15fr_1fr]">
      <section className={panel}>
        <h2 className={title}>{name(strategy)} · Change in profit vs hold</h2>
        <p className={hint}>{family.note}</p>
        <DeltaChart options={chart} selected={rule} onChange={setRule}/>
        <p className={hint}>Choose a row to compare all three accounts with recycled cash.</p>
      </section>
      <section className={panel}>
        <h2 className={title}>{label} · {name(strategy)}</h2>
        <dl className="mt-3 grid grid-cols-2 gap-4 text-sm">
          {[
            ["Exit effect at fixed sizes", fmtSignedUsd(frozen.delta)],
            ["Later sizing effect", fmtSignedUsd(base.net_pnl-frozen.net_pnl)],
            ["Sales / triggers", `${base.exit_legs} / ${base.triggered}`],
            ["Eventual winners sold", base.winners_sold],
            ["Contracts sold", `${base.exit_qty.toLocaleString()} of ${base.contracts.toLocaleString()}`],
            ["Selling fees", fmtUsd(base.exit_fees)],
          ].map(([key,v]) => <div key={key}>
            <dt className="text-[13px] text-[var(--ink-secondary)]">{key}</dt>
            <dd className="text-base font-medium sm:text-xl">{v}</dd>
          </div>)}
        </dl>
        <p className={hint}>Recycling puts sale proceeds back into cash. Realized gains and losses change later order sizes.</p>
      </section>
    </div>

    <section className={panel}>
      <h2 className={title}>Hold or sell · {name(strategy)} · {label}</h2>
      <Grid headers={["Sizing", "Ending value", "Return", "Sharpe", "Max drawdown", "Days held", "Dollar-days"]}
        rows={[metrics("Hold to settlement",hold),metrics("Exit · fixed sizes",frozen),metrics("Exit · recycle",base)]}/>
      <p className={hint}>Days held averages across contracts. Dollar-days measure how much cash trades tied up and for how long.</p>
    </section>
    <div className="grid min-w-0 gap-3 xl:grid-cols-[1.3fr_1fr]">
      <section className={panel}>
        <h2 className={title}>Execution stress · {label}</h2>
        <Grid headers={["Scenario", "Sold", "Return", "Drawdown", "Profit vs hold"]}
          rows={report.scenarios.map(s => {
            const x = test.find(r => r.scenario === s.id)!;
            return [s.label,x.exit_qty.toLocaleString(),pct(x.return_pct),pct(x.max_dd_pct),fmtSignedUsd(x.delta)];
          })}/>
        <p className={hint}>Scheduled exits take the first eligible bid. Other signals wait for the next positive bid. After one sale attempt, unsold contracts settle normally. Historical quotes cannot confirm available size.</p>
      </section>
      {diagnostics && <Evidence diagnostic={diagnostics} split={report.split_date}/>}
    </div>
    {diagnostics && <section className={panel}>
      <h2 className={title}>Did the timing help?</h2>
      <Grid headers={["Fixed sizes", "Rule vs hold", "Random timing vs hold", "Adjusted p-value"]}
        rows={[[label, fmtSignedUsd(diagnostics.placebo_actual), fmtSignedUsd(diagnostics.placebo_mean), diagnostics.placebo_p_holm.toFixed(4)]]}/>
      <p className={hint}>The timing test sells the same quantities at random eligible bids. It uses hindsight to select positions that eventually triggered and sold. A trader could not know that list in advance.</p>
    </section>}
    <p className={hint}>Historical exit study · {report.run_id} · Paper positions unchanged</p>
  </div>;
}
