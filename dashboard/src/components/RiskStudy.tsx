"use client";

import { useState } from "react";
import { Grid } from "./Tearsheets";

type Rule = "A2" | "S3-NO" | "S3-2";
type Cohort = {
  side:string; ev_cents:number; bin:string; films:number; n:number; pred_pct:number; actual_pct:number;
  market_pct:number; brier:number; market_brier:number; est_cents:number; real_cents:number;
  real_ci95:number[] | null; gap_pp:number; gap_ci95:number[] | null;
};
type Account = {films:number;return_pct:number;net_pnl:number;mid_dd_pct:number};
type Replay = Account & {strategy:Rule;yes_cents:number|null;no_cents:number|null;yes_legs:number;yes_pnl:number;no_pnl:number;no_legs:number;mid_sharpe:number};
type Size = Account & {strategy:Rule;strikes:number;kelly_pct:number|null;film_cap_pct:number;portfolio_cap_pct:number;
  n_trades:number;peak_exposure_pct:number;avg_exposure_pct:number;sharpe:number;max_dd_pct:number;cagr_pct:number};
type Diagnostic = {mean_per_opportunity:number;ci95:number[];p_holm:number;random_mean:number;random_p_holm:number;varying_films:number};
export type RiskReport = {
  run_id:string;
  calibration:{thresholds:number[];calibration:Cohort[];confidence_by_ev:Cohort[];replays:Replay[]};
  sizing:{rows:Size[]};
  fills:{rows:(Size & {depth:number;slip:number})[]};
  stress:{scenarios:Record<string,Record<Rule,Account>>;diagnostics:Record<Rule,Diagnostic>};
};
const rules:Rule[] = ["A2","S3-NO","S3-2"];
const label = (k:Rule) => k==="S3-2"?"S3 YES + NO":k;
const fixed = (v:number, d=2) => v==null?"—":v.toFixed(d);
const pct = (v:number) => v==null?"—":fixed(v,1)+"%";
const cents = (v:number) => v==null?"—":fixed(v,1)+"¢";
const range = (v:number[]|null) => v?.length ? v.map(n=>fixed(n,1)).join(" to "):"—";
const money = (v:number) => v.toLocaleString("en-US",{style:"currency",currency:"USD",maximumFractionDigits:0});
const panel = "min-w-0 rounded-lg bg-[var(--surface)] p-4";
const hint = "mt-2 text-[13px] leading-relaxed text-[var(--ink-secondary)]";
const colors = ["#00A746","#3779ec","#8894a5"];

function Pick<T extends string|number>({title,options,value,change,unit=""}:{
  title:string;options:readonly T[];value:T;change:(v:T)=>void;unit?:string;
}) {
  return <div role="group" aria-label={title} className="flex flex-wrap items-center gap-1">
    <span className="mr-1 text-xs text-[var(--ink-secondary)]">{title}</span>
    {options.map(x=><button key={x} type="button" aria-pressed={value===x} onClick={()=>change(x)}
      className="rounded-md border border-[var(--border)] px-2.5 py-1.5 text-[13px] aria-pressed:bg-[var(--ink)] aria-pressed:text-[var(--surface)]">{x}{unit}</button>)}
  </div>;
}

function Balances({rows}:{rows:(Replay|Size)[]}) {
  const scale = Math.max(1,...rows.map(x=>Math.abs(x.return_pct)));
  return <div className="grid gap-2 sm:grid-cols-3">
    {rows.map((x,i)=><div key={x.strategy} className={panel}>
      <div className="flex justify-between text-sm"><span>{label(x.strategy)}</span><span>{x.films} films</span></div>
      <div className="my-2 flex flex-wrap items-baseline gap-2 text-2xl font-medium">{money(10000+x.net_pnl)}
        <span className="text-sm">{pct(x.return_pct)}</span></div>
      <div className="h-1.5 rounded bg-[var(--border)]"><div className="h-full rounded" style={{width:Math.abs(x.return_pct)*100/scale+"%",background:x.return_pct<0?"#ef5339":colors[i]}}/></div>
      <div className={hint}>Daily Sharpe {fixed("sharpe" in x?x.sharpe:x.mid_sharpe)} · Drawdown {pct("sharpe" in x?x.max_dd_pct:x.mid_dd_pct)}</div>
    </div>)}
  </div>;
}

function Forecasts({data}:{data:RiskReport["calibration"]}) {
  const [yes,setYes]=useState(3),[no,setNo]=useState(3);
  const selected=data.calibration.filter(r=>r.ev_cents===(r.side==="YES"?yes:no));
  const accounts=rules.map(k=>data.replays.find(x=>x.strategy===k&&(k==="A2"||x.no_cents===no)&&(k!=="S3-2"||x.yes_cents===yes))!);
  return <>
    <div className="flex flex-wrap gap-3">
      <Pick title="YES minimum EV" options={data.thresholds} value={yes} change={setYes} unit="¢"/>
      <Pick title="NO minimum EV" options={data.thresholds} value={no} change={setNo} unit="¢"/>
    </div>
    <Balances rows={accounts}/>
    <section className={panel}><h3>What the accounts bought</h3>
      <Grid headers={["Strategy","YES orders","YES P&L","NO orders","NO P&L"]} rows={accounts.map(x=>[label(x.strategy),x.yes_legs,money(x.yes_pnl),x.no_legs,money(x.no_pnl)])}/>
    </section>
    <section className={panel}><h3>Forecasts at the selected thresholds</h3>
      <Grid headers={["Side","Films","Quotes","Model","Actual","Market","Brier","Market Brier","Net / contract","95% range (¢)"]}
        rows={selected.map(r=>[r.side,r.films,r.n,pct(r.pred_pct),pct(r.actual_pct),pct(r.market_pct),fixed(r.brier,3),fixed(r.market_brier,3),cents(r.real_cents),range(r.real_ci95)])}/>
      <p className={hint}>First qualifying quote per strike. The accounts above rank and size only the trades they take. Lower Brier scores mean better probability forecasts. Ranges resample whole films.</p>
    </section>
    <section className={panel}><h3>Does confidence match outcomes?</h3>
      <Grid headers={["Side","Win chance","Films","Quotes","Model","Actual","Gap (pp)","95% gap (pp)","Expected","Realized"]}
        rows={data.confidence_by_ev.filter(r=>r.ev_cents===(r.side==="YES"?yes:no)).map(r=>[r.side,r.bin,r.films,r.n,pct(r.pred_pct),pct(r.actual_pct),fixed(r.gap_pp,1),range(r.gap_ci95),cents(r.est_cents),cents(r.real_cents)])}/>
      <p className={hint}>Gap is the observed win rate minus the forecast in percentage points. A high chance of winning can still be expensive.</p>
    </section>
  </>;
}

function Sizes({rows}:{rows:Size[]}) {
  const [film,setFilm]=useState(3),[cap,setCap]=useState(100),[kelly,setKelly]=useState(15),[legs,setLegs]=useState(2);
  const matched=rows.filter(x=>x.film_cap_pct===film&&x.portfolio_cap_pct===cap&&(x.kelly_pct==null||x.kelly_pct===kelly));
  return <>
    <div className="flex flex-wrap gap-3">
      <Pick title="Strikes" options={[1,2,3]} value={legs} change={setLegs}/>
      <Pick title="Kelly · ML" options={[5,15,25,50]} value={kelly} change={setKelly} unit="%"/>
      <Pick title="Film cap" options={[1,3,5,10]} value={film} change={setFilm} unit="%"/>
      <Pick title="Portfolio cap" options={[10,25,50,100]} value={cap} change={setCap} unit="%"/>
    </div>
    <Balances rows={rules.map(k=>matched.find(x=>x.strategy===k&&x.strikes===legs)!)}/>
    <section className={panel}><h3>What changes with more strikes?</h3>
      <Grid headers={["Strategy","Up to","Films","Orders","Peak exposure","Return","CAGR","Max drawdown","Sharpe"]}
        rows={rules.flatMap(k=>matched.filter(x=>x.strategy===k).map(x=>[label(k),x.strikes,x.films,x.n_trades,pct(x.peak_exposure_pct),pct(x.return_pct),pct(x.cagr_pct),pct(x.max_dd_pct),fixed(x.sharpe)]))}/>
      <p className={hint}>All strikes share one film budget. A2 uses a flat stake. ML stakes depend on the forecast. The portfolio cap limits capital committed at entry. No borrowing.</p>
    </section>
  </>;
}

const cases:Record<string,string>={
  base:"Baseline",slip_1c:"+1¢ cost",slip_2c:"+2¢ cost",slip_3c:"+3¢ cost",slip_5c:"+5¢ cost",
  depth_100:"100 contracts",depth_250:"250 contracts",depth_100_slip_2c:"100 contracts + 2¢",depth_100_slip_5c:"100 contracts + 5¢",
  spread_4c:"Spread ≤4¢",spread_2c:"Spread ≤2¢",window_10_5:"T−10 to T−5",window_14_7:"T−14 to T−7",
  price_40_85:"40–85¢",price_45_75:"45–75¢",matched:"Common films",drop_best_1:"Remove top film",drop_best_3:"Remove top 3",drop_best_5:"Remove top 5"
};
function Stress({data,fills}:{data:RiskReport["stress"];fills:RiskReport["fills"]}) {
  const [measure,setMeasure]=useState("Return");
  return <>
    <section className={panel}><h3>How much could chance explain?</h3>
      <Grid headers={["Strategy","$/opportunity","95% range ($)","Adjusted p","Shuffle P&L","Shuffle adj. p","Films with alternatives"]}
        rows={rules.map(k=>{const d=data.diagnostics[k];return [label(k),fixed(d.mean_per_opportunity),range(d.ci95),fixed(d.p_holm,4),money(d.random_mean),fixed(d.random_p_holm,4),d.varying_films];})}/>
      <p className={hint}>The first test flips profit signs by time block and adjusts for three strategies. The shuffle tests strike selection within eligible trades. It keeps the film and trading day fixed.</p>
    </section>
    <section className={panel}><h3>Can larger stakes fill?</h3>
      <Grid headers={["Two strikes","Kelly","Film cap","Base return","+2¢","250 units + 2¢","100 units + 5¢"]}
        rows={fills.rows.filter(x=>x.depth===100000&&x.slip===0).map(x=>{
          const subset=fills.rows.filter(y=>y.strategy===x.strategy&&y.kelly_pct===x.kelly_pct&&y.film_cap_pct===x.film_cap_pct);
          const at=(n:number,c:number)=>pct(subset.find(y=>y.depth===n&&y.slip===c)!.return_pct);
          return [label(x.strategy),x.kelly_pct?x.kelly_pct+"%":"Flat",x.film_cap_pct+"%",pct(x.return_pct),at(100000,2),at(250,2),at(100,5)];
        })}/>
      <p className={hint}>Each limit applies per strike. The extra cost worsens the entry price after selection.</p>
    </section>
    <section className={panel}>
      <Pick title="Stress test" options={["Return","Daily drawdown","Films"]} value={measure} change={setMeasure}/>
      <Grid headers={["Scenario",...rules.map(label)]} rows={Object.entries(data.scenarios).map(([key,books])=>[cases[key]??key,...rules.map(k=>measure==="Films"?books[k].films:pct(measure==="Return"?books[k].return_pct:books[k].mid_dd_pct))])}/>
    </section>
  </>;
}

export function RiskStudy({report}:{report:RiskReport}) {
  const [view,setView]=useState("Calibration");
  return <div className="grid min-w-0 gap-4 tabular-nums">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <Pick title="$10,000 each" options={["Calibration","Position sizing","Stress tests"]} value={view} change={setView}/>
      <span className="text-xs text-[var(--ink-secondary)]">Historical sensitivity · {report.run_id}</span>
    </div>
    {view==="Calibration"?<Forecasts data={report.calibration}/>:view==="Position sizing"?<Sizes rows={report.sizing.rows}/>:<Stress data={report.stress} fills={report.fills}/>}
  </div>;
}
