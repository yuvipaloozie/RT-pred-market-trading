import { useState } from "react";
import { ArrowUpRight, Layers, Radar, Ticket as TicketIcon } from "lucide-react";
import { CartesianGrid, LineChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ReadingGuide } from "./ReadingGuide";
import { depthWarning, rules, strategies, latestDecisions, type FourReport, type Strategy, type Ticket } from "../lib/fourAccounts";
import { fmtSignedUsd, fmtUsd } from "../lib/format";
import type { ActiveTab } from "./TopNav";

function Money({value}: {value: number}) {
  const [amount, cents] = fmtUsd(value).split(".");
  return <>{amount}<span className="cents">.{cents}</span></>;
}

export function AccountDesk({ report, strategy, trades, select, navigate }: {
  report: FourReport; strategy: Strategy; trades: Ticket[];
  select: (strategy: Strategy) => void; navigate: (tab: ActiveTab) => void;
}) {
  const account = report.accounts[strategy];
  const decisions = latestDecisions(report, strategy);
  const held = trades.filter(t => t.status === "open");
  const thin = held.filter(t => t.depth && t.qty > t.depth).length;
  const unknown = held.filter(t => !t.depth).length;
  const settled = trades.filter(t => t.status === "settled").sort((a, b) => a.settlement_ts! - b.settlement_ts!);
  const points = [{ date: "Start", equity: account.capital, ts: 0 }];
  for (const t of settled) {
    const previous = points[points.length - 1];
    const ts = t.settlement_ts!;
    const equity = previous.equity + (t.pnl ?? 0);
    if (ts === previous.ts) previous.equity = equity;
    else points.push({ date: new Date(ts * 1000).toLocaleDateString(), equity, ts });
  }

  const films = decisions.filter(d => d.meta?.markets.length).sort((a,b) =>
    Number(held.some(t=>t.event_id===b.event_id))-Number(held.some(t=>t.event_id===a.event_id)));
  const [view,setView] = useState("");
  const film = films.find(d=>d.event_id===view) ?? films[0];
  const equity = view==="equity" || !film || (!view && settled.length>0);
  const quotes = film?.meta?.markets.map(m=>({date:m.strike+"%",equity:Math.round(100*m.mid_price)}));
  const peak = Math.max(1,...held.map(t=>t.qty));
  const pct = account.equity ? account.locked/account.equity*100 : 0;
  const cards = strategies.filter(k=>k!==strategy);
  const labels = {A2:"Primary", Price:"Price model","S3-NO":"Film model",T21:"21-day model"};
  const totals = [
    ["Available",fmtUsd(account.cash),100-pct],
    ["Fees",fmtUsd(account.fees),account.fees/Math.max(1,trades.reduce((n,t)=>n+t.stake,0))*100],
    ["Settled",account.settled_trades+" / "+trades.length,account.settled_trades/Math.max(1,trades.length)*100]
  ] as const;
  return <div className="paper">
    <section className="balance">
      <div className="row">
        <h1>Paper equity</h1>
        <select aria-label="Paper account" value={strategy} onChange={e=>select(e.target.value as Strategy)}>
          {strategies.map(k=><option key={k} value={k}>{k==="A2"?"A2 · Primary":k}</option>)}
        </select>
      </div>
      <div className="money-line">
        <strong><Money value={account.equity}/></strong>
        <span className={account.net_pnl<0?"red":""}>{account.return_pct.toFixed(2)}%</span>
        <span className={account.net_pnl<0?"red":""}>{fmtSignedUsd(account.net_pnl)}</span>
      </div>
      <div className="row market">
        <span>{equity?"Settled equity":"YES midpoint by strike"}</span>
        <select aria-label="Chart" value={equity?"equity":film.event_id} onChange={e=>setView(e.target.value)}>
          <option value="equity">Equity</option>
          {films.map(d=><option key={d.event_id} value={d.event_id}>{d.title}</option>)}
        </select>
      </div>
      <div style={{height:170}}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={equity?points:quotes} margin={{top:10,right:0,left:14,bottom:0}}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis dataKey="date" tickLine={false} minTickGap={12} fontSize={12} stroke="var(--ink-secondary)" />
            <YAxis orientation="right" domain={equity?["auto","auto"]:[0,100]} width={equity?74:40}
              tickFormatter={n=>equity?fmtUsd(n,0):n+"¢"} axisLine={false} tickLine={false} fontSize={12} stroke="var(--ink-secondary)" />
            <Tooltip contentStyle={{background:"var(--surface)",borderRadius:8}} formatter={n=>equity?[fmtUsd(Number(n)),"Equity"]:[n+"¢","YES"]}/>
            <Line type={equity?"stepAfter":"linear"} dataKey="equity" stroke="var(--ink)" strokeWidth={1.8}
              dot={{r:2,fill:"var(--ink)"}} isAnimationActive={false}/>
          </LineChart>
        </ResponsiveContainer>
      </div>
    </section>
    <section className="compare">
      <div className="row"><h2>Compare accounts</h2><button className="action" onClick={()=>navigate("history")}>Backtest <ArrowUpRight size={16}/></button></div>
      <div className="choices">
        {cards.map(k=>{
          const a=report.accounts[k];
          return <button key={k} title={rules[k]} onClick={()=>select(k)}>
            <span className="row"><b>{k}</b><ArrowUpRight size={19}/></span>
            <strong><Money value={a.equity}/></strong>
            <span className="row"><span>{a.open_trades} open</span><b>{fmtSignedUsd(a.net_pnl)}</b></span>
          </button>;
        })}
      </div>
    </section>
    <section className="depth">
      <div className="row"><h2>Order size</h2><span>{thin} above depth{unknown>0 && " · "+unknown+" unknown"}</span></div>
      {held.length ? <div className="bars">{held.map(t=>
        <div key={t.ticker} title={t.title+" · "+t.qty+" contracts · "+(t.depth||"Unknown")+" quoted"}>
          <small>{t.qty}</small>
          <div className="column" style={{height:120*t.qty/peak}}>
            <div style={{height:Math.min(100,(t.depth??0)/t.qty*100)+"%"}}/>
          </div>
          <small>{t.ticker.split("-").slice(-2).join(" ")}</small>
        </div>)}</div>:<p>No open orders</p>}
      <div className="legend"><i/>Within quote<i/>Above or unknown</div>
      <div className="totals">{totals.map(([key,value,ratio])=><div key={key}>{key}<strong>{value}</strong>
        <div className="meter" style={{backgroundImage:"linear-gradient(to right,var(--lime) "+ratio+"%,var(--border) "+ratio+"%)"}}/>
      </div>)}</div>
    </section>
    <section className="activity">
      <div className="side">
        <button onClick={()=>navigate("scanner")} className="scan-tile">
          <span className="row">Scanner<ArrowUpRight size={18}/></span>
          <span className="scan-count"><Radar size={28}/>{decisions.length} films</span>
        </button>
        <div className="capital">
          <div className="row">Committed<Layers size={18}/></div>
          <div className="ring" style={{background:"conic-gradient(var(--lime) "+pct+"%,var(--ink) 0)"}}>
            <span>{pct.toFixed(1)}%</span>
          </div>
          <strong><Money value={account.locked}/></strong>
        </div>
      </div>
      <div className="orders">
        <div className="row"><h2>Open positions</h2><button className="action" onClick={()=>navigate("ledger")}>View all</button></div>
        {held.length===0 && <p>No open positions</p>}
        {held.slice(0,6).map(t=><div className="order" key={t.ticker}>
          <span className="ticket"><TicketIcon size={19}/></span>
          <div><b>{t.title}</b><small>NO ≤ {t.strike}% · {t.qty} contracts</small></div>
          <div><b>{fmtUsd(t.stake)}</b><small className={depthWarning(t)?"warn":""} title={depthWarning(t)}>
            {depthWarning(t)?(t.depth?t.depth+" quoted":"Unknown"):"In depth"}</small></div>
        </div>)}
        <p>{held.length>6 && "6 of "+held.length+" · "}Full paper fills assumed · fees included</p>
      </div>
    </section>
    <footer>
      <div><b>{strategy} · {labels[strategy]}</b> {rules[strategy]} {account.settled_films>0 && (account.film_wins+"/"+account.settled_films+" films profitable · "+account.max_dd_pct.toFixed(2)+"% drawdown")}</div>
      <ReadingGuide tab="overview"/>
      <span>{report.last_scan?new Date(report.last_scan.ts*1000).toLocaleString():"No scans"} · {report.cadence}</span>
    </footer>
  </div>;
}
