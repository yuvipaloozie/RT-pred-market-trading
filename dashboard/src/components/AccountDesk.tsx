import { StrategyName, strategyInk } from "./StrategyName";
import { ArrowUpRight, ChevronRight, Layers, Radar, Ticket as TicketIcon } from "lucide-react";
import { CartesianGrid, LineChart, Line, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { ReadingGuide } from "./ReadingGuide";
import { depthWarning, labels, rules, strategies, latestDecisions, type PaperReport, type Strategy, type Ticket } from "../lib/paperAccounts";
import { fmtSignedUsd, fmtUsd } from "../lib/format";
import type { ActiveTab } from "./TopNav";

function Money({value}: {value: number}) {
  const [amount, cents] = fmtUsd(value).split(".");
  return <>{amount}<span className="cents">.{cents}</span></>;
}

export function AccountDesk({ report, strategy, trades, select, navigate }: {
  report: PaperReport; strategy: Strategy; trades: Ticket[];
  select: (strategy: Strategy) => void; navigate: (tab: ActiveTab, ticker?: string) => void;
}) {
  const account = report.accounts[strategy];
  const decisions = latestDecisions(report, strategy);
  const held = trades.filter(t => t.status === "open");
  const thin = held.filter(t => t.depth && t.qty > t.depth).length;
  const unknown = held.filter(t => !t.depth).length;
  // Align values by scan even if an account missed a snapshot.
  const scans = new Map<string, {ts: number; values: Partial<Record<Strategy,number>>}>();
  for (const k of strategies) {
    for (const point of report.accounts[k].history) {
      const row = scans.get(point.scan_id) ?? {ts:point.ts, values:{} as Partial<Record<Strategy,number>>};
      row.values[k] = point.equity;
      scans.set(point.scan_id, row);
    }
  }
  const points = [...scans.values()].sort((a,b)=>a.ts-b.ts).map(({ts,values})=>({
    date: new Date(ts*1000).toLocaleString([], {month:"short",day:"numeric",hour:"numeric",minute:"2-digit"}),
    ...values,
  }));
  const overlap = points.length > 0 && points.every(p=>strategies.every(k=>p[k]===p[strategy]));
  const lines = strategies.map((k,i)=>({k,i})).sort((a,b)=>Number(a.k===strategy)-Number(b.k===strategy));
  const palette = strategies.map(k=>strategyInk[k]);
  const pct = account.equity ? account.locked/account.equity*100 : 0;
  const totals = [
    ["Cash",fmtUsd(account.cash),"Available to trade"],
    ["Fees",fmtUsd(account.fees),"Entries and sales"],
    ["Closed",account.settled_trades+" / "+trades.length,"Sold or settled"]
  ] as const;
  return <div className="paper">
    <section className="balance">
      <div className="row">
        <h1><StrategyName id={strategy}>{labels[strategy]}</StrategyName></h1>
        <span className="text-xs text-[var(--ink-secondary)]">Paper balance</span>
      </div>
      <div className="money-line">
        <strong><Money value={account.equity}/></strong>
        <span className={account.net_pnl<0?"red":""}>{account.return_pct.toFixed(2)}%</span>
        <span className={account.net_pnl<0?"red":""}>{fmtSignedUsd(account.net_pnl)}</span>
      </div>
      <div className="row market">
        <span>Closed P&L {fmtSignedUsd(account.realized_pnl)}</span>
        <span>Open P&L {fmtSignedUsd(account.unrealized_pnl)}</span>
      </div>
      <div style={{height:170}}>
        {!points.length?<p>Run the first paper scan to start tracking equity.</p>:
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={points} margin={{top:10,right:0,left:14,bottom:0}}>
            <CartesianGrid stroke="var(--border)" />
            <XAxis dataKey="date" tickLine={false} minTickGap={30} fontSize={11} stroke="var(--ink-secondary)" />
            <YAxis orientation="right" domain={[(v:number)=>Math.min(9999, Math.floor(v-1)),(v:number)=>Math.max(10001,Math.ceil(v+1))]}
              width={74} tickFormatter={n=>fmtUsd(n,0)} axisLine={false} tickLine={false} fontSize={12} stroke="var(--ink-secondary)" />
            <Tooltip contentStyle={{background:"var(--surface)",borderRadius:8}} formatter={n=>fmtUsd(Number(n))}/>
            {lines.map(({k,i})=><Line key={k} type="linear" dataKey={k} name={labels[k]} stroke={palette[i]}
                strokeWidth={k===strategy?2.5:1.5} strokeDasharray={i===1?"5 3":undefined}
                dot={points.length<15?{r:2,fill:palette[i]}:false} isAnimationActive={false}/>)}
          </LineChart>
        </ResponsiveContainer>}
      </div>
      {!overlap && <div className="equity-key">{strategies.map(k=><button key={k} aria-pressed={strategy===k} onClick={()=>select(k)}>
        <StrategyName id={k}>{labels[k]}</StrategyName></button>)}</div>}
      {overlap && <p className="mt-2 text-xs text-[var(--ink-secondary)]">Same value across all accounts</p>}
    </section>
    <section className="compare">
      <div className="row"><h2>Paper accounts</h2><button className="action" onClick={()=>navigate("history")}>Backtest <ArrowUpRight size={16}/></button></div>
      <div className="choices" role="group" aria-label="Select paper account">
        {strategies.map(k=>{
          const a=report.accounts[k];
          return <button key={k} data-strategy={k} title={rules[k]} aria-pressed={strategy===k} onClick={()=>select(k)}>
            <span className="row"><b><StrategyName id={k}>{labels[k]}</StrategyName></b></span>
            <small>{k==="A2"?"Hold":k==="S3-NO"?"½ Kelly · 60% stop":"60% stop"}</small>
            <strong><Money value={a.equity}/></strong>
            <span className="row"><span>{a.open_trades} open</span><b>{fmtSignedUsd(a.net_pnl)}</b></span>
          </button>;
        })}
      </div>
      {strategies.some(k=>{
        const a = report.accounts[k];
        return a.pending_stops || a.stopped_trades || a.stale_marks;
      }) && <div className="stop-summary">
        {strategies.map(k=>{
          const a=report.accounts[k];
          return <span key={k}>{k==="A2"?"No stops":a.pending_stops+" pending · "+a.stopped_trades+" sold"}
          {a.stale_marks>0 && <b className="block text-[var(--warning)]">{a.stale_marks} stale</b>}</span>;
        })}
      </div>}
    </section>
    <section className="depth">
      <div className="row"><h2>Entry fills</h2><span>{thin>0 && thin+" above quote"}{thin>0 && unknown>0 && " · "}{unknown>0 && unknown+" unknown"}</span></div>
      {held.length ? <div className="fill-list">{held.map(t=>
        <button key={t.ticker} title={depthWarning(t)} onClick={()=>navigate("ledger",t.ticker)}>
          <div className="row">
            <b>{t.title} · {t.strike}%</b>
            <span>{t.qty.toLocaleString()} bought · {t.depth?t.depth.toLocaleString()+" quoted":"size unknown"}</span>
          </div>
          <div className="fill-track" aria-hidden="true">
            <div style={{width:Math.min(100,(t.depth??0)/t.qty*100)+"%"}}/>
          </div>
        </button>)}</div>:<p>No open positions</p>}
      <div className="totals">{totals.map(([key,value,description])=><div key={key} title={description}>{key}<strong>{value}</strong>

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
        <div className="row"><h2>Positions</h2><button className="action" onClick={()=>navigate("ledger")}>Ledger</button></div>
        {held.length===0 && <p>No open positions</p>}
        {held.slice(0,6).map(t=><button className="order" key={t.ticker} onClick={()=>navigate("ledger",t.ticker)}>
          <span className="ticket"><TicketIcon size={19}/></span>
          <div><b>{t.title}</b><small>NO ≤ {t.strike}% · {t.qty} contracts</small></div>
          <div><b>{fmtSignedUsd(t.unrealized_pnl)}</b><small className={t.trigger_ts || t.mark_stale?"warn":""} title={depthWarning(t)}>
            {t.trigger_ts?"Stop pending":!t.mark_ts || t.mark==null?"No bid":t.mark_stale?"Stale bid":"Bid "+Math.round(t.mark*100)+"¢"}</small></div>
          <ChevronRight size={16} aria-hidden="true"/>
        </button>)}
      </div>
    </section>
    <footer>
      <div>{account.settled_films>0 && (account.film_wins+"/"+account.settled_films+" films profitable · "+account.max_dd_pct.toFixed(2)+"% drawdown")}</div>
      <ReadingGuide tab="overview"/>
      <span>Since {report.started_ts?new Date(report.started_ts*1000).toLocaleDateString():"first scan"} · Stops on scan</span>
    </footer>
  </div>;
}
