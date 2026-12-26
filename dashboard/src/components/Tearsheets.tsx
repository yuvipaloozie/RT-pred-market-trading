"use client";

import { useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { fmtUsd, fmtSignedUsd } from "../lib/format";

const rules = {
  A2: "NO asks nearest 50¢ · flat 3% budget",
  "S3-NO": "Model ranks NO · fractional Kelly",
  "S3-2": "Model ranks YES and NO · fractional Kelly",
};
type Rule = keyof typeof rules;
const keys = Object.keys(rules) as Rule[];
type Events = {
  films: number; opportunities: number; legs: number; contracts: number; wins: number;
  win_pct: number; net_pnl: number; return_pct: number; cost: number; fees: number;
  roi_pct: number; profit_factor: number; mean_film: number; mean_win: number; mean_loss: number;
  net_cents: number; mean_days: number; per100: number; ci95: number[]; event_sharpe: number;
};
type Risk = {
  return_pct: number; cagr_pct: number; vol_pct: number; sharpe: number; sortino: number; calmar: number;
  max_dd_pct: number; weekly_sharpe: number; worst_day_pct: number; best_day_pct: number;
  avg_exposure_pct: number;
};
type Marks = {
  nav: number[]; bid_nav: number[]; settled_nav: number[];
  metrics: Record<"mid" | "bid" | "settled", Risk>;
  coverage: { leg_days: number; fresh: number; stale: number; fallback: number; fresh_pct: number };
};
type Period = {opportunities: number; films: number; net_pnl: number; per_opportunity: number; roi_pct: number};
type Frequency = {
  annual: (Period & {year: number; listings: number})[];
  rolling: (Period & {date: string; listings: number})[];
  low: Period; high: Period; busy_per_opportunity_ci: number[];
  delta: {per_opportunity: number; per_opportunity_ci: number[]; roi_pct: number; roi_pct_ci: number[]};
  adjusted: {per_opportunity: number; per_opportunity_ci: number[]};
};
export type TearsheetsReport = {
  run_id: string; events: Record<Rule, Events>;
  marks: {start: string; end: string; dates: string[]; strategies: Record<Rule, Marks>};
  frequency: {median_listings: number; strategies: Record<Rule, Frequency>};
  comparison: {
    yes_details: {title:string; strike:number; entry_ts:number; price:number; prob:number; qty:number; fee:number; pnl:number}[];
    yes_legs: number; yes_films: number; yes_pnl: number; no_pnl: number; delta_vs_no: number;
    ci95: number[]; changed_films: number; yes_wins: number; yes_est_cents: number;
    no_est_cents: number; yes_real_cents: number; no_real_cents: number;
  };
};

const pct = (x: number) => x == null ? "—" : x.toFixed(2) + "%";
const fixed = (x: number) => x == null ? "—" : x.toFixed(2);
const cents = (x: number) => fixed(x) + "¢";
const interval = (x: number[]) => x.map(v => fmtSignedUsd(v)).join(" to ");
const panel = "min-w-0 rounded-lg bg-[var(--surface)] p-3 sm:p-5";
const hint = "mt-3 text-[13px] leading-relaxed text-[var(--ink-secondary)]";
const columns = "grid gap-3 xl:grid-cols-[1.25fr_1fr]";

export function Grid({headers, rows}: {headers: string[]; rows: (number|string)[][]}) {
  return <div className="mt-3 overflow-x-auto">
    <table className="w-full whitespace-nowrap text-right text-xs sm:text-sm">
      <thead className="text-[var(--ink-secondary)]"><tr>{headers.map((h,i) =>
        <th className="pb-2 pl-3 font-medium first:pl-0 first:text-left" key={i}>{h}</th>)}</tr></thead>
      <tbody>{rows.map(row => <tr key={row.slice(0,3).join("-")} className="border-t border-[var(--border)]">
        {row.map((v,i) => <td key={i} className="py-2 pl-3 first:pl-0 first:text-left last:font-medium">{v}</td>)}
      </tr>)}</tbody>
    </table>
  </div>;
}

function Trend({data, lines, dollars=false}: {
  data: {date: string}[]; lines: string[][]; dollars?: boolean;
}) {
  return <>
    <div className="my-3 flex flex-wrap gap-x-4 gap-y-1 text-xs">
      {lines.map(([key,name,color]) => <span key={key} className="inline-flex items-center gap-1">
        <i className="h-2.5 w-2.5 rounded-sm" style={{background:color}}/>{name}</span>)}
    </div>
    <div className="h-60">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{top:8,right:26,bottom:0,left:0}}>
          <CartesianGrid vertical={false} stroke="var(--border)"/>
          <XAxis dataKey="date" tickFormatter={d=>String(d).slice(0,7)} fontSize={11} minTickGap={36}
            tickLine={false} stroke="var(--ink-secondary)"/>
          <YAxis width={dollars?62:34} tickFormatter={v=>dollars?fmtUsd(v,0):String(v)} fontSize={11}
            domain={[dollars?"auto":0,"auto"]} axisLine={false} tickLine={false} stroke="var(--ink-secondary)"/>
          <Tooltip contentStyle={{background:"var(--surface)",borderRadius:8}} itemStyle={{color:"var(--ink)"}}
            formatter={v=>dollars?fmtUsd(Number(v)):String(v)}/>
          {lines.map(([key,name,color],i) => <Line key={key} name={name} dataKey={key} stroke={color}
            strokeWidth={i===lines.length-1?2:1.5} dot={false} isAnimationActive={false}/>)}
        </LineChart>
      </ResponsiveContainer>
    </div>
  </>;
}

function Calendar({marks,rule}: {marks: TearsheetsReport["marks"];rule: Rule}) {
  const {nav,settled_nav,bid_nav,metrics,coverage} = marks.strategies[rule];
  const series = marks.dates.map((date,i)=>({date,mid:nav[i],settled:settled_nav[i],bid:bid_nav[i]}));
  const row = (label:string,key:keyof Risk,format:(n:number)=>string=fixed) =>
    [label,format(metrics.mid[key]),format(metrics.bid[key]),format(metrics.settled[key])];
  return <div className={columns}>
    <div className={panel}>
      <h2 className="text-lg font-medium">Daily portfolio value</h2>
      <Trend dollars data={series} lines={[["settled","Settlement only","var(--ink-muted)"],
        ["bid","Bid","var(--variant-blue)"],["mid","Midpoint","var(--positive)"]]}/>
      <p className={hint}>Quotes up to 24 hours old covered {pct(coverage.fresh_pct)} of {coverage.leg_days.toLocaleString()} open position days.
        {" "}{coverage.stale} used a stale mark and {coverage.fallback} used entry price.</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-medium">Risk by valuation method</h2>
      <Grid headers={["","Mid","Bid","Settled"]} rows={[
        row("Total return","return_pct",pct),row("Annual growth","cagr_pct",pct),row("Annual volatility","vol_pct",pct),row("Avg. committed","avg_exposure_pct",pct),
        row("Sharpe · daily","sharpe"),row("Sharpe · weekly","weekly_sharpe"),
        row("Sortino","sortino"),row("Calmar","calmar"),row("Max drawdown","max_dd_pct",pct),
        row("Worst day","worst_day_pct",pct),row("Best day","best_day_pct",pct),
      ]}/>
      <p className={hint}>The midpoint values open trades halfway between quotes. The bid estimates sale value before exit fees. Settlement carries trades at cost. Both Sharpe ratios include quiet periods and are annualized.</p>
    </div>
  </div>;
}

function EventsSheet({report,rule}:{report:TearsheetsReport;rule:Rule}) {
  const e=report.events[rule], c=report.comparison, both=report.events["S3-2"];
  return <div className={columns}>
    <div className={panel}>
      <h2 className="text-lg font-medium">{rule} per film</h2>
      <dl className="my-3 grid grid-cols-2 gap-3 sm:grid-cols-3">
        {[
          ["Net per film",fmtSignedUsd(e.mean_film)],["Win rate",pct(e.win_pct)],["Net per contract",cents(e.net_cents)],
          ["Profit per 100 films",fmtUsd(e.per100)],["Average win",fmtUsd(e.mean_win)],["Average loss",fmtUsd(e.mean_loss)],
          ["Profit factor",fixed(e.profit_factor)],["Event Sharpe",fixed(e.event_sharpe)],["Days held",fixed(e.mean_days)],
          ["Total risked",fmtUsd(e.cost)],["Fees",fmtUsd(e.fees)],["Profit / cost",pct(e.roi_pct)],
        ].map(([label,v])=><div key={label} className="border-b border-[var(--border)] pb-2">
          <dt className="text-xs text-[var(--ink-secondary)]">{label}</dt><dd className="text-lg font-medium">{v}</dd>
        </div>)}
      </dl>
      <p className={hint}>{e.wins} wins across {e.films} traded films, {e.legs} orders and {e.contracts.toLocaleString()} contracts.
        The 95% interval for mean profit per traded film is {interval(e.ci95)}. Event Sharpe divides mean film return by its standard deviation without annualizing.</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-medium">Did buying YES help?</h2>
      <p className={hint}>S3-2 checks each side at its own ask. A trade needs at least 3¢ of estimated edge after fees. The model ranks candidates by expected return on cost.</p>
      <Grid headers={["S3-2","Orders","Est. edge","Realized","Profit"]} rows={[
        ["NO",both.legs-c.yes_legs,cents(c.no_est_cents),cents(c.no_real_cents),fmtSignedUsd(c.no_pnl)],
        ["YES",c.yes_legs,cents(c.yes_est_cents),cents(c.yes_real_cents),fmtSignedUsd(c.yes_pnl)],
      ]}/>
      <p className={hint}>Edge and realized profit are in cents per contract. {c.yes_wins} of {c.yes_legs} YES orders won across {c.yes_films} films.</p>
      <div className="mt-5 text-sm">S3-2 minus S3-NO</div>
      <strong className={c.delta_vs_no<0?"text-2xl text-[var(--negative)]":"text-2xl text-[var(--positive)]"}>{fmtSignedUsd(c.delta_vs_no)}</strong>
      <p className={hint}>Allowing YES changed the selection on {c.changed_films} films. The small YES sample limits what we can infer. The 95% interval for the difference per opportunity is {interval(c.ci95)}, counting skips as zero.</p>
    </div>
    <div className={panel+" xl:col-span-2"}>
      <h2 className="text-lg font-medium">Every YES order · S3-2</h2>
      <Grid headers={["Film","Entry (UTC)","YES above","Ask","Model YES","Quantity","Fee","Net P&L"]}
        rows={c.yes_details.map(t=>[t.title,new Date(t.entry_ts*1000).toISOString().slice(0,10),
          t.strike+"%",cents(t.price*100),pct(t.prob*100),t.qty,fmtUsd(t.fee),fmtSignedUsd(t.pnl)])}/>
    </div>
  </div>;
}

function FrequencySheet({frequency,rule}:{frequency:TearsheetsReport["frequency"];rule:Rule}) {
  const {annual,rolling,low,high,delta,adjusted}=frequency.strategies[rule];
  const stats=(x:Period)=>[x.opportunities,x.films,fmtSignedUsd(x.per_opportunity),pct(x.roi_pct)];
  const uncertain=adjusted.per_opportunity_ci[0]<=0 && adjusted.per_opportunity_ci[1]>=0;
  return <div className={columns}>
    <div className={panel}>
      <h2 className="text-lg font-medium">Trailing 52 weeks</h2>
      <Trend data={rolling} lines={[["listings","New markets","var(--ink-muted)"],
        ["opportunities","Eligible films","var(--variant-blue)"],["films","Traded films","var(--positive)"]]}/>
      <Grid headers={["Year","Listed","Eligible","Traded","Net / eligible","ROI"]}
        rows={annual.map(x=>[x.year,x.listings,...stats(x)])}/>
      <p className={hint}>Each film market counts once at opening. Eligible films are grouped by their first scan and credited with eventual profit, even if settlement came later. First and last years are partial.</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-medium">Does the edge hold in busy markets?</h2>
      <p className={hint}>A busy period had more than {frequency.median_listings} other film listings in the previous 28 days. Skipped opportunities count as zero profit. ROI divides profit by dollars risked, including fees.</p>
      <Grid headers={["Period","Eligible","Traded","Net / eligible","ROI"]}
        rows={[["Quiet",...stats(low)],["Busy",...stats(high)]]}/>
      <p className={hint}>Busy periods earned {fmtSignedUsd(high.per_opportunity)} per eligible film. The 95% interval runs from {interval(frequency.strategies[rule].busy_per_opportunity_ci)}.</p>
      <h3 className="mt-5 font-medium">Busy minus quiet · per eligible film</h3>
      <Grid headers={["Comparison","Change","95% interval"]} rows={[
        ["Observed",fmtSignedUsd(delta.per_opportunity),interval(delta.per_opportunity_ci)],
        ["Time adjusted",fmtSignedUsd(adjusted.per_opportunity),interval(adjusted.per_opportunity_ci)],
      ]}/>
      <p className={hint}>We account for a linear time trend and resample four-week blocks. {uncertain && "The adjusted interval includes both gains and losses. "}More listings appeared in later years. The changing film mix and archive coverage make it hard to isolate the effect of frequency.</p>
    </div>
  </div>;
}

const sheets = ["Per film","Calendar","Frequency"] as const;
export function Tearsheets({report}:{report:TearsheetsReport}) {
  const [rule,setRule]=useState<Rule>("A2");
  const [sheet,setSheet]=useState<typeof sheets[number]>("Calendar");
  return <section className="space-y-4 tabular-nums">
    <div className="record-head">
      <h1>Strategy tearsheets</h1>
      <div className="account-tabs" role="group" aria-label="Analysis">
        {sheets.map(x=><button type="button" key={x} aria-pressed={x===sheet} onClick={()=>setSheet(x)}>{x}</button>)}
      </div>
    </div>
    <div className="grid grid-cols-3 gap-1.5 sm:gap-2" role="group" aria-label="Historical strategy">
      {keys.map(k=>{
        const e=report.events[k];
        return <button key={k} aria-pressed={rule===k} type="button" onClick={()=>setRule(k)}
          className="flex min-w-0 flex-wrap items-center justify-between gap-x-3 gap-y-1 rounded-lg bg-[var(--surface)] px-2 py-2 text-left text-xs sm:px-4 sm:py-3 sm:text-sm hover:bg-[var(--surface-hover)] aria-pressed:bg-[var(--lime)] aria-pressed:text-[#091606]">
          <b className="font-semibold">{k}</b><span className="font-semibold sm:text-lg">{fmtSignedUsd(e.net_pnl)}</span>
          <span className="hidden w-full text-[13px] md:block">{rules[k]}</span>
        </button>;
      })}
    </div>
    <p className="text-[13px] text-[var(--ink-secondary)]"><span className="block md:hidden">{rule} · {rules[rule]}</span>Net profit on $10,000 each · {report.marks.start} to {report.marks.end} · Full simulated fills · 3% cap per film</p>
    {sheet==="Calendar" && <Calendar marks={report.marks} rule={rule}/>}
    {sheet==="Per film" && <EventsSheet report={report} rule={rule}/>}
    {sheet==="Frequency" && <FrequencySheet frequency={report.frequency} rule={rule}/>}
    <p className={hint}>Historical replay {report.run_id} · The first qualifying daily scan occurs 14 to 5 days before close. Past review counts and actual fill sizes are unverified.</p>
  </section>;
}

