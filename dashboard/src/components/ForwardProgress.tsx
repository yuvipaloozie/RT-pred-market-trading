import { fmtSignedUsd } from "../lib/format";

const scanStatus = {
  success: "Scan complete",
  failed: "Scan failed",
  empty: "No markets found",
  running: "Awaiting scan results",
};

export type ForwardReport = { status: "missing" } | {
  cohort_id: string;
  run_id: string | null;
  registered_at: string;
  last_attempt_at: string | null;
  status: keyof typeof scanStatus;
  opportunities: number;
  completed: number;
  minimum_events: number;
  minimum_weeks: number;
  weeks: number;
  book_rejections: Record<string, number>;
  events_filled: Record<string, number>;
  sample_ready: boolean;
  sleeve_pnl: Record<string, number>;
  paired: Record<string, { mean: number; ci: number[] | null } | null>;
};

export function ForwardProgress({ report, replayId }: {
  report: ForwardReport | null;
  replayId?: string;
}) {
  if (!report || report.status === "missing") {
    return (
      <p className="mb-3 text-sm text-[var(--ink-secondary)]">
        {report ? "No forward test report yet." : "Forward test unavailable. Check the report and reload."}
      </p>
    );
  }
  const mismatch = report.run_id && replayId && report.run_id !== replayId;
  return (
    <details className="mb-4 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4 text-sm tabular-nums">
      <summary className="cursor-pointer">
        <strong>Forward paper test</strong>
        <span className="mx-3">{report.completed} of {report.minimum_events} films · {report.weeks} of {report.minimum_weeks} closing weeks</span>
        <progress className="mr-3 h-2 w-24 accent-[var(--positive)]" aria-label="Completed films"
          max={report.minimum_events} value={report.completed} />
        <span className={report.status === "failed" ? "text-[var(--negative)]" : "text-[var(--ink-secondary)]"}>
          {scanStatus[report.status]} {report.last_attempt_at && "· " + new Date(report.last_attempt_at).toLocaleString()}
        </span>
        {mismatch && <span className="ml-2">Registered against an earlier replay</span>}
      </summary>
      <div className="mt-4 grid gap-4 border-t border-[var(--border)] pt-3 text-xs md:grid-cols-2">
        <div className="space-y-2 break-words text-[var(--ink-secondary)]">
          <p>{report.opportunities} eligible films, {report.opportunities - report.completed} pending.
            {" "}The comparison includes films where a strategy skipped the trade.</p>
          <p>This earlier forward test uses a separate ledger. Scanning the four accounts leaves it unchanged.</p>
          {Object.keys(report.book_rejections).length > 0 &&
            <p>Rejected quotes · {Object.entries(report.book_rejections).map(([name, count]) =>
              name.replaceAll("_", " ") + " (" + count + ")").join(", ")}</p>}
          <p>{report.sample_ready ? "Minimum sample reached." : "Still collecting outcomes."}
            {" "}The sample target alone cannot establish an advantage.</p>
          <p>Registered {new Date(report.registered_at).toLocaleString()} · <span title={report.cohort_id}>Cohort {report.cohort_id.slice(0,12)}</span>
            {report.run_id && " · Replay " + report.run_id}</p>
        </div>
        <table className="w-full text-right">
          <caption className="pb-2 text-left font-medium">Completed films · M3 profit difference per film</caption>
          <thead className="text-[var(--ink-secondary)]">
            <tr><th className="text-left">Model</th><th>Fills</th><th>Total P&amp;L</th><th>M3 minus model</th><th>95% interval</th></tr>
          </thead>
          <tbody>{["M3", "NO", "M2"].map(model => {
            const pair = report.paired[model];
            return (
              <tr key={model} className="border-t border-[var(--border)]">
                <td className="py-2 text-left">{model}</td>
                <td>{report.events_filled[model]}</td>
                <td>{report.completed ? fmtSignedUsd(report.sleeve_pnl[model]) : "—"}</td>
                <td>{pair ? fmtSignedUsd(pair.mean) : "—"}</td>
                <td>{pair?.ci ? pair.ci.map(v => fmtSignedUsd(v)).join(" to ") : "—"}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
    </details>
  );
}
