export const strategies = ["A2", "Price", "S3-NO", "T21"] as const;
export type Strategy = typeof strategies[number];

export const rules: Record<Strategy, string> = {
  A2: "Split up to 3% of equity across the two eligible NO contracts nearest 50¢.",
  Price: "Use market prices to screen A2 contracts for overpriced YES quotes.",
  "S3-NO": "Rank NO contracts by expected return after fees and size them by estimated edge.",
  T21: "Add film records from 21 days before close to the price model.",
};

export type Account = {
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
  fee: number; stake: number; status: "open" | "settled"; result: "yes" | "no" | null;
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

export type FourReport = {
  primary: "A2"; paper_only: true; cadence: string; accounts: Record<Strategy, Account>;
  trades: Ticket[]; decisions: Decision[];
  last_scan: {scan_id: string; ts: number; decisions: Decision[]; meta?: {warnings?: string[]}} | null;
  scans: number;
  scan_status: {
    state: "idle" | "running" | "success" | "error";
    error: string | null; started_at: number | null; finished_at: number | null;
  };
};

export const timestamp = (ts: number | null) => ts ? new Date(1000 * ts).toLocaleString() : "—";

export function depthWarning(t: Ticket) {
  if (!t.depth) return "Depth unavailable at entry";
  return t.qty > t.depth ? `Only ${t.depth} quoted at entry` : "";
}

export function latestDecisions(report: FourReport, strategy: Strategy) {
  if (!report.last_scan) return [];
  return report.last_scan.decisions.filter(d => d.strategy === strategy);
}
