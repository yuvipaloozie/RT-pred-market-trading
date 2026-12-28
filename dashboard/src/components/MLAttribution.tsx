import data from "../lib/mlAttribution.json";
import { fmtSignedUsd } from "../lib/format";
import { StrategyName } from "./StrategyName";

const pct = (value:number) => value.toFixed(2)+"%";
const [low, high] = data.selection_ci95;

export function MLAttribution() {
  return <section className="grid min-w-0 grid-cols-1 gap-4 tabular-nums">
    <div className="record-head">
      <h1>ML selection vs sizing</h1>
      <span className="text-sm text-[var(--ink-secondary)]">Historical · $10k each · 60% stop · Full fills</span>
    </div>
    <div className="min-w-0 rounded-xl bg-[var(--surface)] p-4 sm:p-6">
      <div className="grid gap-4 sm:grid-cols-3">
        {([["Selection & timing",data.selection],["Half Kelly",data.sizing],["Net change",data.total]] as const)
          .map(([name,value])=><div key={name} className="flex items-center justify-between gap-2 sm:block">
            <h2 className="text-sm">{name}</h2>
            <strong className={"text-xl font-semibold sm:text-2xl "+(value<0?"loss":"profit")}>{fmtSignedUsd(value)}</strong>
          </div>)}
      </div>
      <div className="mt-5 overflow-x-auto">
        <table aria-label="Historical profit and risk comparison" className="ladder whitespace-nowrap [&_td]:!px-3 [&_th]:!px-3">
          <thead><tr>{["Rule","Films","Orders","Net P&L","Return","Sharpe","Max drawdown","Peak exposure"].map(h=><th key={h}>{h}</th>)}</tr></thead>
          <tbody>{data.rows.map((r,i)=><tr key={r.label}>
            <td>{i===1?r.label:<StrategyName id={i===0?"A2-Protected":"S3-NO"}>{r.label}</StrategyName>}</td>
            <td>{r.films}</td><td>{r.n_trades}</td><td>{fmtSignedUsd(r.net_pnl)}</td>
            <td>{pct(r.return_pct)}</td><td>{r.sharpe.toFixed(3)}</td>
            <td>{pct(r.max_dd_pct)}</td><td>{pct(r.peak_exposure_pct)}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <p className="mt-4 text-sm">S3-NO Fixed uses the model’s picks with A2’s flat 3% film budget. It’s a backtest only.</p>
    </div>
    <div className="grid gap-3 text-sm sm:grid-cols-2">
      <div className="rounded-xl bg-[var(--surface)] p-4">
        <h2 className="mb-2 text-base font-medium">Where the gain came from</h2>
        <p>Skipping {data.skipped_films} films saved {fmtSignedUsd(data.skipped)}. Shared films added {fmtSignedUsd(data.shared)}, including {data.changed_dates} changes in entry date.</p>
        <p className="mt-2">Half Kelly changed {data.changed_qty} of {data.rows[1].n_trades} order sizes. Entries and exit times stayed the same.</p>
      </div>
      <div className="rounded-xl bg-[var(--surface)] p-4">
        <h2 className="mb-2 text-base font-medium">Selection &amp; timing · 95% interval</h2>
        <p className="text-lg">{fmtSignedUsd(low,0)} to {fmtSignedUsd(high,0)}</p>
        <p>The interval includes zero. The model’s advantage remains uncertain.</p>
        <details className="reading-guide"><summary>Method</summary>
          Paired film profits by A2 entry date. Skips count as zero. We resampled {data.blocks} occupied {data.block_days}-day blocks {data.draws.toLocaleString("en-US")} times. This keeps realized position sizes.
        </details>
      </div>
    </div>
  </section>;
}
