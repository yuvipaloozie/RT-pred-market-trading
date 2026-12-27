import { useEffect, useState } from "react";
import { ArrowUp, Search } from "lucide-react";
import { depthWarning, labels, latestDecisions, rules, strategies, timestamp, type PaperReport, type Decision, type Strategy, type Ticket } from "../lib/paperAccounts";
import { fmtCents, fmtPct, fmtSignedCents, fmtSignedUsd, fmtUsd } from "../lib/format";
import type { OverviewResponse } from "../lib/types";
import { ForwardProgress, type ForwardReport } from "./ForwardProgress";
import { PaperLedgerView } from "./PaperLedgerView";

const reasons: Record<string, string> = {
  filled: "Paper order recorded", partial_fill: "Some orders filled", already_entered: "Previously entered",
  stale_quote: "Stale quote", no_signal: "Skipped", outside_window: "Outside the entry window", review_gate: "Review check blocked entry",
  invalid_quote: "Invalid quote", fee_edge: "Edge too small after fees", no_cash: "Insufficient cash",
};

const day = (ts:number) => new Date(ts*1000).toLocaleDateString("en-US",{month:"short",day:"numeric"});

function Toolbar({options,items,filter,change,query,search,placeholder}:{
  options:Record<string,string>; items:{status:string}[]; filter:string; change:(v:string)=>void;
  query:string; search:(v:string)=>void; placeholder:string;
}) {
  return <div className="record-tools" id="record-list">
    <div role="group" aria-label="Filter results">{Object.entries(options).map(([id,label])=>
      <button key={id} aria-pressed={filter===id} onClick={()=>change(id)}>{label}
        <span>{id==="all"?items.length:items.filter(t=>t.status===id).length}</span>
      </button>)}</div>
    <label><Search size={16}/><input type="search" aria-label={placeholder} placeholder={placeholder} value={query}
      onChange={e=>search(e.target.value)}/></label>
  </div>;
}

function showRecord(){
  if(window.matchMedia("(max-width: 959px)").matches || document.querySelector(".trade-row")){
    requestAnimationFrame(()=>{
      const panel=document.getElementById("record-info");
      panel?.focus({preventScroll:true});
      panel?.scrollIntoView({block:"nearest"});
    });
  }
}

function Back(){
  return <a className="return-list" href="#record-list"><ArrowUp size={15}/>Back to list</a>;
}

function badge(d:Decision){
  if(d.status==="filled") return ["good","New order"];
  if(d.status==="duplicate") return ["good","Prior entry"];
  const reason=d.ledger_reason || d.reason;
  if(reason==="outside_window" || reason.startsWith("Outside")) return ["neutral","Outside window"];
  if(reason==="Reviews published" || (reason==="review_gate" && (d.meta?.reviews??0)>0)) return ["bad","Reviewed"];
  return ["caution","Skipped"];
}

function positionStatus(t:Ticket) {
  if (t.status==="stopped") return ["neutral","Stopped"];
  if (t.status==="settled") return t.win?["good","Won"]:["bad","Lost"];
  if (t.trigger_ts) return ["caution","Triggered"];
  if (t.mark_stale) return ["caution","Stale bid"];
  return ["good","Open"];
}

function profit(t:Ticket) {
  const v = t.status==="open"?t.unrealized_pnl:t.pnl;
  return <b className={v==null?"pending":v<0?"loss":"profit"}>{v==null?"—":fmtSignedUsd(v)}</b>;
}

function FilmComparison({report,film}:{report:PaperReport;film:string}) {
  return <div className="film-comparison">
    {strategies.map(k=>{
      const d=latestDecisions(report,k).find(r=>r.event_id===film);
      const trades=report.trades.filter(t=>t.event_id===film && t.strategy===k);
      return <div key={k}>
        <b>{labels[k]}</b>
        {trades.length?trades.map(t=><small key={t.ticker}>{t.strike}% · {positionStatus(t)[1]}</small>):
          <small title={d?.ledger_reason || d?.reason}>{d?badge(d)[1]:"No decision"}</small>}
      </div>;
    })}
  </div>;
}

export function AccountScanner({strategy,decisions,trades,report}:{strategy:Strategy;decisions:Decision[];trades:Ticket[];report:PaperReport}) {
  const [filter,setFilter]=useState("all");
  const [query,setQuery]=useState("");
  const [selected,select]=useState("");
  const rows=decisions.filter(d=>(filter==="all"||d.status===filter) &&
    d.title.toLowerCase().includes(query.toLowerCase().trim()))
    .sort((a,b)=>Number(a.status==="skipped")-Number(b.status==="skipped"));
  const film=rows.find(d=>d.event_id===selected)??rows[0];
  const meta=film?.meta;
  const outcome=film?.ledger_reason || film?.reason;
  return <section className="records">
    <Toolbar options={{all:"All",filled:"New orders",duplicate:"Prior entries",skipped:"Skipped"}} items={decisions}
      filter={filter} change={setFilter} query={query} search={setQuery} placeholder="Search films"/>
    {!film?<p>No films match this filter.</p>:<div className="record-split">
      <div className="book-list">
        <div className="film-row book-label"><span>Film</span><span>Close</span><span title="Final critic score implied by the market">Market %</span><span>Decision</span></div>
        {rows.map(d=>{
          const [color,label]=badge(d);
          return <button key={d.event_id} className="film-row" aria-pressed={film===d}
            onClick={()=>{select(d.event_id);showRecord()}}>
            <span><b>{d.title}</b><small>{d.meta?.markets.length??0} {d.meta?.markets.length===1?"strike":"strikes"}
              {d.meta?.rt_checked && d.meta.reviews!=null && " · "+d.meta.reviews+" reviews"}</small></span>
            <span title={timestamp(d.close_ts)}>{day(d.close_ts)}</span>
            <span>{d.meta?.implied_mean?.toFixed(1)??"—"}{d.meta?.implied_mean!=null?"%":""}</span>
            <span className={"tag "+color}>{label}</span>
          </button>
        })}
      </div>
      <aside id="record-info" tabIndex={-1}>
        <Back/>
        <h2>{film.title}</h2>
        <p>{reasons[outcome]??outcome}{film.reason!==outcome && film.reason!=="Eligible" && " · "+film.reason}
          {" · "}{meta?.rt_checked && meta.reviews!=null ? (meta.rt_url?.startsWith("https://")?<a href={meta.rt_url} target="_blank" rel="noreferrer">{meta.reviews} critic reviews</a>:meta.reviews+" critic reviews"):"Reviews unverified"}</p>
        <FilmComparison report={report} film={film.event_id}/>
        <p className="quote-guide">YES wins above the threshold. Buy NO at the ask and sell at the bid.</p>
        <table className="ladder" aria-label={film.title+" quotes by critic score"}>
          <thead><tr><th>YES &gt;</th><th>YES bid</th><th>YES ask</th><th>YES mid</th><th>NO bid</th><th>NO ask</th><th title="NO quantity at the ask">Available</th><th>Held</th></tr></thead>
          <tbody>{meta?.markets.map(m=>{
            const order=trades.find(t=>t.ticker===m.ticker && t.status==="open");
            return <tr key={m.ticker} className={order?"owned":""}>
              <td title={m.ticker}>{m.strike}%</td><td>{fmtCents(m.yes_bid,0)}</td><td>{fmtCents(m.yes_ask,0)}</td>
              <td>{fmtCents(m.mid_price)}</td><td>{fmtCents(1-m.yes_ask,0)}</td><td><b>{fmtCents(1-m.yes_bid,0)}</b></td>
              <td>{m.yes_bid_depth??"—"}</td><td>{order?.qty??"—"}</td>
            </tr>;
          })}</tbody>
        </table>
        {!meta?.markets.length && <p>No quotes recorded</p>}
        <p>{film.event_id} · Closes {timestamp(film.close_ts)} · Market estimate {meta?.implied_mean?.toFixed(1) ?? "—"}{meta?.implied_mean!=null && "%"}</p>
        <small>{labels[strategy]} · {rules[strategy]}</small>
      </aside>
    </div>}
  </section>;
}

export function AccountLedger({strategy,trades,report}:{strategy:Strategy;trades:Ticket[];report:PaperReport}) {
  const [filter,setFilter]=useState("all");
  const [query,setQuery]=useState("");
  const [selected,select]=useState("");
  const rows=trades.filter(t=>(filter==="all"||t.status===filter) &&
    (t.title+" "+t.ticker).toLowerCase().includes(query.toLowerCase().trim()));
  const t=rows.find(r=>r.ticker===selected)??rows[0];
  return <section className="records">
    <Toolbar options={{all:"All",open:"Open",stopped:"Stopped",settled:"Settled"}} items={trades} filter={filter} change={setFilter}
      query={query} search={setQuery} placeholder="Search film or contract"/>
    <p>{labels[strategy]} · {report.accounts[strategy].open_trades} open · {report.accounts[strategy].pending_stops} stops pending · {report.accounts[strategy].stopped_trades} stopped · Realized {fmtSignedUsd(report.accounts[strategy].realized_pnl)} · Open P&L {fmtSignedUsd(report.accounts[strategy].unrealized_pnl)}</p>
    {!t?<p>No positions match this filter.</p>:<>
      <div className="book-list">
        <div className="trade-row book-label">{["Film","Position","Entry","Qty","Bid / exit","Fees","Cost","Close","Status","P&L"].map(k=><span key={k}>{k}</span>)}</div>
        {rows.map(r=><button key={r.ticker} className="trade-row" aria-pressed={t===r}
          onClick={()=>{select(r.ticker);showRecord()}}>
          <span><b>{r.title}</b><small>{r.ticker} · {day(r.entry_ts)}</small>{depthWarning(r) && <small className="quote-warning">{r.depth ? r.qty+" bought · "+r.depth+" quoted" : "Entry size unknown"}</small>}</span>
          <span className="tag no">NO ≤ {r.strike}%</span>
          <span>{fmtCents(r.price,0)}</span><span>{r.qty}</span>
          <span className={r.status==="open"&&r.mark_stale?"tag caution":""}>{r.status==="settled"?"—":r.status==="open"&&!r.mark_ts?"No bid":fmtCents(r.status==="open"?r.mark:r.exit_price,0)}</span>
          <span>{fmtUsd(r.fee+(r.exit_fee??0))}</span><b>{fmtUsd(r.stake)}</b><span>{day(r.close_ts)}</span>
          <span className={"tag "+positionStatus(r)[0]}>{positionStatus(r)[1]}</span>
          {profit(r)}
        </button>)}
      </div>
      <p>Cost includes entry fees. Open profit uses the latest NO bid when available.</p>
      <aside id="record-info" tabIndex={-1}><Back/>
        <h2>{t.title} · NO ≤ {t.strike}%</h2>
        <FilmComparison report={report} film={t.event_id}/>
        {depthWarning(t) && <p className="quote-warning">{depthWarning(t)}</p>}
        <dl>{[
          ["Entered",timestamp(t.entry_ts)],["Market close",timestamp(t.close_ts)],["Quote time",timestamp(t.quote_ts)],
          ["Entry fee",fmtUsd(t.fee)],["Available at entry",t.depth||"Unknown"],["Target stake",fmtPct(t.fraction,2)],
          [strategy!=="S3-NO"?"NO midpoint":"Model NO",fmtPct(t.prob,1)],
          ...(strategy==="S3-NO"?[["Estimated edge after fees",fmtSignedCents(t.edge)]]:[]),
          ["Stop level",strategy==="A2"?"Hold":fmtCents(t.price*0.4)],
          ...(t.status==="open"?[[!t.mark_ts?"At entry · no bid":t.mark_stale?"Last bid · stale":"Last bid",fmtCents(t.mark,0)],["Marked",timestamp(t.mark_ts)]]:[]),
          ...(t.trigger_ts?[["Stop triggered",timestamp(t.trigger_ts)],["Trigger bid",fmtCents(t.trigger_price,0)]]:[]),
          ...(t.status==="stopped"?[
            ["Sold",timestamp(t.exit_ts)],["Sale price",fmtCents(t.exit_price,0)],["Sale fee",fmtUsd(t.exit_fee)],
            ["Net sale",fmtUsd(t.payout)]
          ]:[["Settlement",timestamp(t.settlement_ts)],["Payout",t.payout==null?"Pending":fmtUsd(t.payout)]])
        ].map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
      </aside>
    </>}
  </section>;
}

type Archived = {
  accounts:Record<string,{equity:number;open_trades:number}>;
  trades:Ticket[]; last_scan:{ts:number}|null;
};

export function Archive() {
  const [legacy,setLegacy]=useState<Archived|null>(null);
  const [unavailable,setUnavailable]=useState(false);
  const [desk, setDesk] = useState<OverviewResponse | null>(null);
  const [forward, setForward] = useState<ForwardReport | null>(null);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function read(key: string) {
      const response = await fetch("/api/" + key, {cache: "no-store", signal: controller.signal});
      if (!response.ok) throw new Error();
      return response.json();
    }
    read("four").then(setLegacy).catch(()=>{if(!controller.signal.aborted) setUnavailable(true)});
    read("overview").then(setDesk).catch(() => {if (!controller.signal.aborted) setError(true);});
    read("forward").then(setForward).catch(() => {});
    return () => controller.abort();
  }, []);
  return <>
    <h1 className="text-xl font-semibold">Earlier paper archive</h1>
    <p className="my-3 text-sm text-[var(--ink-secondary)]">Archive balances stay separate from the three current accounts.</p>
    {legacy?<section className="records">
      <h2>Previous four accounts · Last scan {timestamp(legacy.last_scan?.ts??null)}</h2>
      <p>{Object.entries(legacy.accounts).map(([key,a])=>key+" "+fmtUsd(a.equity)+" · "+a.open_trades+" open").join("   /   ")}</p>
      <div className="overflow-x-auto rounded-lg bg-[var(--surface)] mb-6">
        <table className="ladder whitespace-nowrap">
          <thead><tr>{["Account","Film","Entered","Position","Price","Qty","Cost","Status","P&L"].map(h=><th key={h}>{h}</th>)}</tr></thead>
          <tbody>{legacy.trades.map(t=><tr key={t.strategy+t.ticker}>
            <td>{t.strategy}</td><td title={t.ticker}>{t.title}</td><td>{timestamp(t.entry_ts)}</td><td>NO ≤ {t.strike}%</td>
            <td>{fmtCents(t.price,0)}</td><td>{t.qty}</td><td>{fmtUsd(t.stake)}</td><td>{positionStatus(t)[1]}</td><td>{fmtSignedUsd(t.pnl)}</td>
          </tr>)}</tbody>
        </table>
      </div>
    </section>:<p>{unavailable?"Previous four accounts unavailable.":"Loading prior accounts…"}</p>}
    {forward && <ForwardProgress report={forward} />}
    {desk ? <PaperLedgerView orders={desk.paper_orders} upcomingEvents={desk.upcoming_events} /> :
      <p role="status">{error ? "Earlier ledger unavailable." : "Loading earlier orders…"}</p>}
  </>;
}
