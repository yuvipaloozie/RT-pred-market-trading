import { useEffect, useState } from "react";
import { ArrowUp, Search } from "lucide-react";
import { depthWarning, rules, timestamp, type Decision, type Strategy, type Ticket } from "../lib/fourAccounts";
import { fmtCents, fmtPct, fmtSignedCents, fmtSignedUsd, fmtUsd } from "../lib/format";
import type { OverviewResponse } from "../lib/types";
import { ForwardProgress, type ForwardReport } from "./ForwardProgress";
import { PaperLedgerView } from "./PaperLedgerView";

const reasons: Record<string, string> = {
  filled: "Paper order recorded", partial_fill: "Some orders filled", already_entered: "Previously entered",
  no_signal: "Skipped", outside_window: "Outside the entry window", review_gate: "Review check blocked entry",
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
  if(d.status==="duplicate") return ["good","Entered"];
  const reason=d.ledger_reason || d.reason;
  if(reason.startsWith("Outside")) return ["neutral","Outside window"];
  if(reason==="Reviews published") return ["bad","Reviewed"];
  return ["caution","Skipped"];
}

export function AccountScanner({strategy,decisions,trades}:{strategy:Strategy;decisions:Decision[];trades:Ticket[]}) {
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
    <Toolbar options={{all:"All",filled:"New",duplicate:"Entered",skipped:"Skipped"}} items={decisions}
      filter={filter} change={setFilter} query={query} search={setQuery} placeholder="Search films"/>
    {!film?<p>No matching films</p>:<div className="record-split">
      <div className="book-list">
        <div className="film-row book-label"><span>Film</span><span>Close</span><span>Forecast</span><span>Decision</span></div>
        {rows.map(d=>{
          const [color,label]=badge(d);
          return <button key={d.event_id} className="film-row" aria-pressed={film===d}
            onClick={()=>{select(d.event_id);showRecord()}}>
            <span><b>{d.title}</b><small>{d.meta?.markets.length??0} strikes
              {d.meta?.rt_checked && " · "+d.meta.reviews+" reviews"}</small></span>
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
          {" · "}{meta?.rt_url?.startsWith("https://")?<a href={meta.rt_url} target="_blank" rel="noreferrer">{meta.reviews} critic reviews</a>:"Reviews unverified"}</p>
        <table className="ladder">
          <thead><tr><th>YES &gt;</th><th>Bid</th><th>Ask</th><th>Mid</th><th>NO ask</th><th>Depth</th><th>Held</th></tr></thead>
          <tbody>{meta?.markets.map(m=>{
            const order=trades.find(t=>t.ticker===m.ticker && t.status==="open");
            return <tr key={m.ticker} className={order?"owned":""}>
              <td title={m.ticker}>{m.strike}%</td><td>{fmtCents(m.yes_bid,0)}</td><td>{fmtCents(m.yes_ask,0)}</td>
              <td>{fmtCents(m.mid_price)}</td><td><b>{fmtCents(1-m.yes_bid,0)}</b></td>
              <td>{m.yes_bid_depth??"—"}</td><td>{order?.qty??"—"}</td>
            </tr>;
          })}</tbody>
        </table>
        {!meta?.markets.length && <p>No quotes recorded</p>}
        <p>{film.event_id} · Closes {timestamp(film.close_ts)} · Forecast {meta?.implied_mean?.toFixed(1) ?? "—"}{meta?.implied_mean!=null && "%"}</p>
        <small>{strategy} · {rules[strategy]}</small>
      </aside>
    </div>}
  </section>;
}

export function AccountLedger({strategy,trades}:{strategy:Strategy;trades:Ticket[]}) {
  const [filter,setFilter]=useState("all");
  const [query,setQuery]=useState("");
  const [selected,select]=useState("");
  const rows=trades.filter(t=>(filter==="all"||t.status===filter) &&
    (t.title+" "+t.ticker).toLowerCase().includes(query.toLowerCase().trim()));
  const t=rows.find(r=>r.ticker===selected)??rows[0];
  return <section className="records">
    <Toolbar options={{all:"All",open:"Open",settled:"Settled"}} items={trades} filter={filter} change={setFilter}
      query={query} search={setQuery} placeholder="Search film or contract"/>
    {!t?<p>No matching orders</p>:<>
      <div className="book-list">
        <div className="trade-row book-label">{["Film","Position","Price","Qty","Depth","Fee","Cost","Close","Status","P&L"].map(k=><span key={k}>{k}</span>)}</div>
        {rows.map(r=><button key={r.ticker} className="trade-row" aria-pressed={t===r}
          onClick={()=>{select(r.ticker);showRecord()}}>
          <span><b>{r.title}</b><small>{r.ticker} · {day(r.entry_ts)}</small></span>
          <span className="tag no">NO ≤ {r.strike}%</span>
          <span>{fmtCents(r.price,0)}</span><span>{r.qty}</span>
          <span className={depthWarning(r)?"tag caution":""} title={depthWarning(r)}>{r.depth||"—"}</span>
          <span>{fmtUsd(r.fee)}</span><b>{fmtUsd(r.stake)}</b><span>{day(r.close_ts)}</span>
          <span className={"tag "+(r.status==="open"?"good":r.win?"good":"bad")}>{r.status==="open"?"Open":r.win?"Won":"Lost"}</span>
          <b className={r.pnl==null?"pending":r.pnl<0?"loss":"profit"}>{r.pnl==null?"—":fmtSignedUsd(r.pnl)}</b>
        </button>)}
      </div>
      <p>Full paper fills · Cost includes fees · Amber marks missing or insufficient depth at entry.</p>
      <aside id="record-info" tabIndex={-1}><Back/>
        <h2>{t.title} · NO ≤ {t.strike}%</h2>
        <dl>{[
          ["Entered",timestamp(t.entry_ts)],["Market close",timestamp(t.close_ts)],["Quote time",timestamp(t.quote_ts)],
          ["Fee",fmtUsd(t.fee)],["Entry depth",t.depth||"Unknown"],["Target stake",fmtPct(t.fraction,2)],
          [strategy==="A2"?"NO midpoint":"Model NO",fmtPct(t.prob,1)],
          ["Edge after fees",strategy==="A2"?"No model":fmtSignedCents(t.edge)],
          ["Settlement",timestamp(t.settlement_ts)],["Payout",t.payout==null?"Pending":fmtUsd(t.payout)]
        ].map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
      </aside>
    </>}
  </section>;
}

export function Archive() {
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
    read("overview").then(setDesk).catch(() => {if (!controller.signal.aborted) setError(true);});
    read("forward").then(setForward).catch(() => {});
    return () => controller.abort();
  }, []);
  return <>
    <h1 className="text-xl font-semibold">Earlier paper archive</h1>
    <p className="my-3 text-sm text-[var(--ink-secondary)]">Read-only history. These accounts have separate balances and are excluded from the four-account test.</p>
    {forward && <ForwardProgress report={forward} />}
    {desk ? <PaperLedgerView orders={desk.paper_orders} upcomingEvents={desk.upcoming_events} /> :
      <p role="status">{error ? "Earlier ledger unavailable." : "Loading earlier orders…"}</p>}
  </>;
}
