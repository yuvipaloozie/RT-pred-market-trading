import { StrategyName } from "./StrategyName";
import { useEffect, useId, useRef, useState, type ReactNode } from "react";
import { ArrowUpRight, ChevronDown, Search } from "lucide-react";
import { depthWarning, labels, latestDecisions, strategies, timestamp, type PaperReport, type Decision, type Strategy, type Ticket } from "../lib/paperAccounts";
import { fmtCents, fmtPct, fmtSignedCents, fmtSignedUsd, fmtUsd } from "../lib/format";
import type { OverviewResponse } from "../lib/types";
import { ForwardProgress, type ForwardReport } from "./ForwardProgress";
import { PaperLedgerView } from "./PaperLedgerView";

const reasons: Record<string, string> = {
  filled: "Paper order recorded", partial_fill: "Some orders filled", already_entered: "Prior entry",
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

function ExpandRow({kind, open, toggle, summary, children}:{
  kind:"film"|"position"; open:boolean; toggle:()=>void; summary:ReactNode; children:ReactNode
}) {
  const id = useId();
  const trigger=useRef<HTMLButtonElement>(null);
  useEffect(()=>{
    if (!open) return;
    // A taller row above this one may still be collapsing.
    const timer=window.setTimeout(()=>{
      const button=trigger.current;
      if (!button) return;
      const rect=button.getBoundingClientRect();
      if (rect.top<0 || rect.bottom>window.innerHeight-100) {
        button.scrollIntoView({block:"start"});
      }
    },260);
    return ()=>window.clearTimeout(timer);
  },[open]);
  // Keep previously opened details mounted while the grid closes.
  const [visited, setVisited] = useState(open);
  return <div className="expand-row">
    <button ref={trigger} className={kind==="film"?"film-row":"film-row position-row"} aria-expanded={open} aria-controls={id} onClick={()=>{setVisited(true);toggle()}}>
      {summary}<ChevronDown size={16} aria-hidden="true"/>
    </button>
    <div className="row-details" id={id} inert={!open}>
      <div>{(visited || open) && children}</div>
    </div>
  </div>;
}

function badge(d:Decision){
  if(d.status==="filled") return ["good","New order"];
  if(d.status==="duplicate") return ["good","Prior entry"];
  const reason=d.ledger_reason || d.reason;
  if(reason==="outside_window" || reason.startsWith("Outside")) return ["neutral","Outside window"];
  if(reason==="Reviews published" || (reason==="review_gate" && (d.meta?.reviews??0)>0)) return ["bad","Reviewed"];
  return ["caution","Skipped"];
}

function positionStatus(t:Position) {
  if (t.status==="stopped") return ["neutral","Stopped"];
  if (t.status==="settled") return t.win?["good","Won"]:["bad","Lost"];
  if (t.trigger_ts) return ["caution","Triggered"];
  if (t.mark_stale) return ["caution","Stale bid"];
  return ["good","Open"];
}

function profit(t:Position) {
  const v = t.status==="open"?t.unrealized_pnl:t.pnl;
  return <b className={v==null?"pending":v<0?"loss":"profit"}>{v==null?"—":fmtSignedUsd(v)}</b>;
}

function FilmComparison({report,film}:{report:PaperReport;film:string}) {
  return <div className="film-comparison">
    {strategies.map(k=>{
      const d=latestDecisions(report,k).find(r=>r.event_id===film);
      const trades=report.trades.filter(t=>t.event_id===film && t.strategy===k);
      return <div key={k}>
        <b><StrategyName id={k}>{labels[k]}</StrategyName></b>
        {trades.length?trades.map(t=><small key={t.ticker}>{t.strike}% · {positionStatus(t)[1]}</small>):
          <small title={d?.ledger_reason || d?.reason}>{d?badge(d)[1]:"No decision"}</small>}
      </div>;
    })}
  </div>;
}

export function AccountScanner({decisions,trades,report,openTrade,selected,select}:{openTrade:(ticker:string)=>void;selected:string;select:(id:string)=>void;decisions:Decision[];trades:Ticket[];report:PaperReport}) {
  const [filter,setFilter]=useState("all");
  const [query,setQuery]=useState("");
  const rows=decisions.filter(d=>(filter==="all"||d.status===filter) &&
    d.title.toLowerCase().includes(query.toLowerCase().trim()))
    .sort((a,b)=>Number(a.status==="skipped")-Number(b.status==="skipped"));
  const [full,setFull]=useState(false);
  return <section className="records">
    <Toolbar options={{all:"All",filled:"New",duplicate:"Prior",skipped:"Skipped"}} items={decisions}
      filter={filter} change={setFilter} query={query} search={setQuery} placeholder="Search films"/>
    {!rows.length?<p>No films match this filter.</p>:<>
      <div className="book-list">
        <div className="film-row book-label"><span>Film</span><span>Close</span><span title="Final critic score implied by the market">Score est.</span><span>Decision</span><span/></div>
        {rows.map(d=>{
          const [color,label]=badge(d);
          const meta=d.meta;
          const outcome=d.ledger_reason || d.reason;
          return <ExpandRow key={d.event_id} kind="film" open={selected===d.event_id}
            toggle={()=>select(selected===d.event_id?"":d.event_id)} summary={<>
            <b>{d.title}</b>
            <span title={timestamp(d.close_ts)}>{day(d.close_ts)}</span>
            <span>{d.meta?.implied_mean!=null?d.meta.implied_mean.toFixed(1)+"%":"—"}</span>
            <span className={"tag "+color}>{label}</span>
          </>}>
          <aside>
            <div className="quote-head">
              <div><b>{meta?.markets.length??0} {meta?.markets.length===1?"strike":"strikes"}</b> · {meta?.rt_checked && meta.reviews!=null ?
                (meta.rt_url?.startsWith("https://")?<a href={meta.rt_url} target="_blank" rel="noreferrer">{meta.reviews} critic reviews</a>:meta.reviews+" reviews"):"Reviews unverified"}</div>
              <button aria-pressed={full} onClick={()=>setFull(!full)}>{full?"Hide YES":"Show YES"}</button>
            </div>
            <small>{outcome && (reasons[outcome]??outcome)} · {d.event_id} · {timestamp(d.close_ts)}</small>
            <div className="overflow-x-auto">
        <table className="ladder" aria-label={d.title+" quotes by critic score"}>
          <thead><tr><th>NO ≤</th>{full && <><th>YES bid</th><th>YES ask</th><th>YES mid</th></>}<th>NO bid</th><th>NO ask</th><th title="NO quantity at the ask">Available</th><th>Held</th></tr></thead>
          <tbody>{meta?.markets.map(m=>{
            const order=trades.find(t=>t.ticker===m.ticker && t.status==="open");
            return <tr key={m.ticker} className={order?"owned":""}>
              <td title={m.ticker}>{m.strike}%</td>{full && <><td>{fmtCents(m.yes_bid,0)}</td><td>{fmtCents(m.yes_ask,0)}</td>
              <td>{fmtCents(m.mid_price)}</td></>}<td>{fmtCents(1-m.yes_ask,0)}</td><td><b>{fmtCents(1-m.yes_bid,0)}</b></td>
              <td>{m.yes_bid_depth?.toLocaleString()??"—"}</td><td>{order?<button className="held-link" aria-label={"Open "+order.ticker+" in ledger"} onClick={()=>openTrade(order.ticker)}>{order.qty}<ArrowUpRight size={13} aria-hidden="true"/></button>:"—"}</td>
            </tr>;
          })}</tbody>
        </table>
        {!meta?.markets.length && <p>No quotes recorded</p>}
            </div>
            <FilmComparison report={report} film={d.event_id}/>
          </aside>
          </ExpandRow>
        })}
      </div>
    </>}
  </section>;
}

type Position = Pick<Ticket, "status"|"title"|"ticker"|"price"|"qty"|"stake"|"strike"|"depth"|"pnl"|"win"|"entry_ts"|"close_ts"|"fee"|"settlement_ts"|"payout"> &
  Partial<Pick<Ticket,"trigger_ts"|"mark_stale"|"unrealized_pnl">> & {strategy:string};

function PositionList<T extends Position>({trades,selected,select,archive=false,children}:{
  trades:T[]; selected:string; select:(id:string)=>void; archive?:boolean; children:(t:T)=>ReactNode;
}) {
  const [filter,setFilter]=useState("all");
  const [query,setQuery]=useState("");
  const rows=trades.filter(t=>(filter==="all"||t.status===filter) &&
    (t.title+" "+t.ticker+" "+t.strategy).toLowerCase().includes(query.toLowerCase().trim()));
  const options:Record<string,string>={all:"All",open:"Open"};
  if (!archive || trades.some(t=>t.status==="stopped")) options.stopped="Stopped";
  options.settled="Settled";
  return <section className="records">
    <Toolbar options={options} items={trades} filter={filter} change={setFilter}
      query={query} search={setQuery} placeholder="Search film or contract"/>
    {!rows.length?<p>No positions match this filter.</p>:
      <div className="book-list">
        <div className="film-row position-row book-label"><span>Film</span><span>Cost</span><span>P&L</span><span>Status</span><span/></div>
        {rows.map(t=>{
          const id=archive?t.strategy+"/"+t.ticker:t.ticker;
          const [tone,status]=positionStatus(t);
          return <ExpandRow key={id} kind="position" open={selected===id}
            toggle={()=>select(selected===id?"":id)} summary={<>
              <span><b>{t.title}</b> <span className="strike-label">NO ≤ {t.strike}%</span>
                <small>{archive && t.strategy+" · "}{t.qty} × {fmtCents(t.price,0)}
                  {depthWarning(t) && <span className="depth-note"> · {t.depth?t.depth+" quoted":"Size unknown"}</span>}
                </small>
              </span>
              <span>{fmtUsd(t.stake)}</span>
              {profit(t)}
              <span className={"tag "+tone}>{status}</span>
            </>}>
            <aside>
              <div className="quote-head"><b>{t.ticker}</b><span>{day(t.entry_ts)} → {day(t.close_ts)}</span></div>
              {depthWarning(t) && <small className="quote-warning">{depthWarning(t)}</small>}
              {children(t)}
            </aside>
          </ExpandRow>;
        })}
      </div>}
  </section>;
}

export function AccountLedger({strategy,trades,report,selected,select}:{selected:string;select:(id:string)=>void;strategy:Strategy;trades:Ticket[];report:PaperReport}) {
  return <PositionList trades={trades} selected={selected} select={select}>{t=><>
        <dl>{[
          ["Entry",fmtCents(t.price,0)],["Contracts",t.qty],["Cost",fmtUsd(t.stake)],
          ["Entry fee",fmtUsd(t.fee)],["Quoted size",t.depth||"Unknown"],["Target stake",fmtPct(t.fraction,2)],
          [strategy.startsWith("S3-NO")?"Model NO":"NO midpoint",fmtPct(t.prob,1)],
          ...(strategy.startsWith("S3-NO")?[["Net edge",fmtSignedCents(t.edge)]]:[]),
          ["Stop level",strategy==="A2"?"Hold":fmtCents(t.price*0.4)],
          ...(t.status==="open"?[[!t.mark_ts?"At entry · no bid":t.mark_stale?"Last bid · stale":"Last bid",fmtCents(t.mark,0)]]:[]),
          ...(t.trigger_ts?[["Stop triggered",timestamp(t.trigger_ts)],["Trigger bid",fmtCents(t.trigger_price,0)]]:[]),
          ...(t.status==="stopped"?[
            ["Sold",timestamp(t.exit_ts)],["Sale price",fmtCents(t.exit_price,0)],["Sale fee",fmtUsd(t.exit_fee)],
            ["Net sale",fmtUsd(t.payout)]
          ]:t.status==="settled"?[["Payout",t.payout==null?"Pending":fmtUsd(t.payout)]]:[])
        ].map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
        <div className="film-comparison">
          {strategies.map(k=>{
            const leg=report.trades.find(r=>r.strategy===k && r.ticker===t.ticker);
            return <div key={k}><b><StrategyName id={k}>{labels[k]}</StrategyName></b>
              {leg?<><small>{leg.qty} × {fmtCents(leg.price,0)} · {positionStatus(leg)[1]}</small>{profit(leg)}</>:<small>No trade</small>}
            </div>;
          })}
        </div>
        <details className="timing">
          <summary>Order times</summary>
          <dl>
            <div><dt>Entry quote</dt><dd>{timestamp(t.quote_ts)}</dd></div>
            <div><dt>Entered</dt><dd>{timestamp(t.entry_ts)}</dd></div>
            {t.mark_ts!=null && <div><dt>Last mark</dt><dd>{timestamp(t.mark_ts)}</dd></div>}
            <div><dt>Market close</dt><dd>{timestamp(t.close_ts)}</dd></div>
            {t.settlement_ts!=null && <div><dt>Settled</dt><dd>{timestamp(t.settlement_ts)}</dd></div>}
          </dl>
        </details>
  </>}</PositionList>;
}

type Archived = {
  accounts:Record<string,{equity:number;open_trades:number}>;
  trades:Position[]; last_scan:{ts:number}|null;
};

export function Archive() {
  const [account,setAccount]=useState("all");
  const [selected,select]=useState("");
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
  const trades=legacy?.trades.filter(t=>account==="all" || t.strategy===account)??[];
  return <>
    {legacy?<div className="archive-ledger">
      <div className="archive-accounts" role="group" aria-label="Archived accounts">
        <button aria-pressed={account==="all"} onClick={()=>setAccount("all")}>All accounts</button>
        {Object.entries(legacy.accounts).map(([key,a])=>
          <button key={key} aria-pressed={account===key} onClick={()=>setAccount(key)}>
            {key} <span>{fmtUsd(a.equity)}</span>
          </button>)}
      </div>
      <PositionList archive trades={trades} selected={selected} select={select}>{t=>
        <dl>{[
          ["Account",t.strategy],["Entered",timestamp(t.entry_ts)],["Entry",fmtCents(t.price,0)],
          ["Contracts",t.qty],["Quoted size",t.depth||"Unknown"],["Entry fee",fmtUsd(t.fee)],
          ["Cost",fmtUsd(t.stake)],["Market close",timestamp(t.close_ts)],
          ...(t.settlement_ts?[["Settled",timestamp(t.settlement_ts)],["Payout",fmtUsd(t.payout)]]:[])
        ].map(([key,value])=><div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
      }</PositionList>
      <div className="record-footer">Archived snapshot · {timestamp(legacy.last_scan?.ts??null)}</div>
    </div>:<p role="status">{unavailable?"Archived accounts unavailable.":"Loading archived accounts…"}</p>}
    <details className="archive-extra"><summary>Earlier paper orders</summary>
      {desk ? <PaperLedgerView orders={desk.paper_orders} upcomingEvents={desk.upcoming_events} /> :
        <p role="status">{error ? "Earlier ledger unavailable." : "Loading earlier orders…"}</p>}
    </details>
    {forward && <details className="archive-extra"><summary>Forward validation</summary><ForwardProgress report={forward} /></details>}
  </>;
}
