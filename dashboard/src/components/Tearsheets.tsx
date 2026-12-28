"use client";

import { StrategyName, strategyInk } from "./StrategyName";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "./ui/tabs";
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
            strokeDasharray={i===0?"2 4":i===1?"6 4":undefined} strokeWidth={i===lines.length-1?2:1.5} dot={false} isAnimationActive={false}/>)}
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
      <h2 className="text-lg font-medium">Account value</h2>
      <Trend dollars data={series} lines={[["settled","Settlement only","var(--ink-muted)"],
        ["bid","Bid","var(--ink)"],["mid","Midpoint",strategyInk[rule]]]}/>
      <p className={hint}>{pct(coverage.fresh_pct)} fresh quotes · {coverage.stale} stale · {coverage.fallback} at cost</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-medium">Risk & return</h2>
      <Grid headers={["","Mid","Bid","Settled"]} rows={[
        row("Total return","return_pct",pct),row("Annual growth","cagr_pct",pct),row("Annual volatility","vol_pct",pct),row("Avg. committed","avg_exposure_pct",pct),
        row("Sharpe · daily","sharpe"),row("Sharpe · weekly","weekly_sharpe"),
        row("Sortino","sortino"),row("Calmar","calmar"),row("Max drawdown","max_dd_pct",pct),
        row("Worst day","worst_day_pct",pct),row("Best day","best_day_pct",pct),
      ]}/>
      <p className={hint}>Annualized Sharpe includes inactive periods.</p>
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
      <p className={hint}>S3-2 ranks both sides by return on cost. Minimum edge after fees is 3¢.</p>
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
        ["opportunities","Eligible films","var(--variant-blue)"],["films","Traded films",strategyInk[rule]]]}/>
      <Grid headers={["Year","Listed","Eligible","Traded","Net / eligible","ROI"]}
        rows={annual.map(x=>[x.year,x.listings,...stats(x)])}/>
      <p className={hint}>Each film market counts once at opening. Eligible films are grouped by their first scan and credited with eventual profit, even if settlement came later. First and last years are partial.</p>
    </div>
    <div className={panel}>
      <h2 className="text-lg font-medium">Busy vs quiet markets</h2>
      <p className={hint}>Busy = over {frequency.median_listings} listings in 28 days. Skips earn $0. ROI includes fees.</p>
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
  return <Tabs className="report-tabs" value={sheet} onValueChange={v=>setSheet(v as typeof sheet)}>
    <div className="record-head">
      <h1>Historical P&amp;L</h1>
      <TabsList aria-label="Analysis" className="sheet-switch">
        {sheets.map(x=><TabsTrigger key={x} value={x}>{x}</TabsTrigger>)}
      </TabsList>
    </div>
    <div className="strategy-strip" role="group" aria-label="Historical strategy">
      {keys.map(k=><button key={k} data-strategy={k} aria-pressed={rule===k}
        title={rules[k]} type="button" onClick={()=>setRule(k)}>
        <StrategyName id={k}>{k}</StrategyName>
        <strong>{fmtSignedUsd(report.events[k].net_pnl)}</strong>
      </button>)}
    </div>
    <div className="report-context">
      <span>$10k each · 3% per film · Full fills assumed</span>
      <span>{report.marks.start} – {report.marks.end}</span>
    </div>
    <TabsContent value="Calendar"><Calendar marks={report.marks} rule={rule}/></TabsContent>
    <TabsContent value="Per film"><EventsSheet report={report} rule={rule}/></TabsContent>
    <TabsContent value="Frequency"><FrequencySheet frequency={report.frequency} rule={rule}/></TabsContent>
    <details className="reading-guide">
      <summary>Rules &amp; assumptions</summary>
      <dl>{keys.map(k=><div key={k}><dt><StrategyName id={k}>{k}</StrategyName></dt><dd>{rules[k]}</dd></div>)}</dl>
      <p>First eligible daily scan, 14 to 5 days before close. Review counts and fill sizes are unverified.</p>
      <p>Mid uses the quote midpoint. Bid excludes sale fees. Settled carries positions at cost.
        Quotes within 24 hours count as fresh. Run {report.run_id}.</p>
    </details>
  </Tabs>;
}
