export const strategies = ["A2", "A2-Protected", "S3-NO", "S3-NO-6"] as const;
export type Strategy = typeof strategies[number];

export const labels: Record<Strategy, string> = {
  A2: "A2 Control",
  "A2-Protected": "A2 Protected",
  "S3-NO": "S3-NO Protected",
  "S3-NO-6": "S3-NO Protected 6%",
};
export const rules: Record<Strategy, string> = {
  A2: "Buy NO at up to two thresholds nearest 50¢. Hold until settlement.",
  "A2-Protected": "Use the same entries as A2. A 60% drop triggers a sale on a later scan.",
  "S3-NO": "Rank NO contracts by expected return after fees. Half Kelly, capped at 3% per film.",
  "S3-NO-6": "Same model, half Kelly and stop as S3-NO Protected. The film cap rises to 6%.",
};

export type Account = {
  realized_pnl: number; unrealized_pnl: number; stopped_trades: number;
  pending_stops: number; stale_marks: number;
  history: {scan_id: string; ts: number; equity: number; cash: number; net_pnl: number}[];
  strategy: Strategy; capital: number; cash: number; equity: number; locked: number;
  net_pnl: number; return_pct: number; max_dd_pct: number; films: number;
  open_films: number; settled_films: number; film_wins: number; n_trades: number;
  open_trades: number; settled_trades: number; wins: number; losses: number;
  contracts: number; fees: number; abstentions: number;
};

export type Ticket = {
  strategy: Strategy; event_id: string; title: string; close_ts: number;
  scan_id: string; entry_ts: number; quote_ts: number; ticker: string;
  strike: number; side: "NO"; price: number; depth: number | null;
  prob: number | null; edge: number | null; fraction: number; qty: number;
  fee: number; stake: number; status: "open" | "settled" | "stopped"; result: "yes" | "no" | null;
  mark_stale: boolean; mark: number | null; mark_ts: number | null; trigger_ts: number | null; trigger_price: number | null;
  exit_ts: number | null; exit_price: number | null; exit_fee: number | null;
  unrealized_pnl: number | null;
  settlement_ts: number | null; payout: number | null; pnl: number | null; win: 0 | 1 | null;
};

export type Decision = {
  strategy: Strategy; event_id: string; title: string; close_ts: number; scan_id: string;
  entry_ts: number; reason: string; status: "filled" | "skipped" | "duplicate";
  ledger_reason?: string;
  meta?: {
    rt_checked: boolean; reviews: number | null; rt_url: string | null; implied_mean: number | null;
    markets: { ticker: string; strike: number; yes_bid: number; yes_ask: number; mid_price: number; yes_bid_depth?: number }[];
  };
};

export type PaperReport = {
  started_ts: number | null; primary: "A2"; paper_only: true; cadence: string; accounts: Record<Strategy, Account>;
  trades: Ticket[]; decisions: Decision[];
  last_scan: {scan_id: string; ts: number; decisions: Decision[]; meta?: {warnings?: string[]}} | null;
  scans: number;
  scan_status: {
    state: "idle" | "running" | "success" | "error";
    error: string | null; started_at: number | null; finished_at: number | null;
  };
};

export const timestamp = (ts: number | null) => ts ? new Date(1000 * ts).toLocaleString() : "—";

export function depthWarning(t: Pick<Ticket,"qty"|"depth">) {
  if (!t.depth) return "The entry quote did not show an available quantity.";
  return t.qty > t.depth ? `The paper account bought ${t.qty} contracts. The entry quote offered ${t.depth}.` : "";
}

export function latestDecisions(report: PaperReport, strategy: Strategy) {
  if (!report.last_scan) return [];
  return report.last_scan.decisions.filter(d => d.strategy === strategy);
}
