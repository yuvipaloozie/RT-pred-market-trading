export interface ScanSummary {
  scan_id: string;
  scanned_at: string;
  n_events: number;
  n_markets: number;
  n_signals: number;
}

export interface PortfolioSummary {
  sizing_method: "flat" | "kelly";
  legacy_orders: number;
  initial_bankroll: number;
  current_bankroll_taker: number;
  current_bankroll_maker: number;
  realized_pnl_taker: number;
  realized_pnl_maker: number;
  open_risk_usd: number;
  total_orders: number;
  open_orders: number;
  settled_orders: number;
  win_rate: number | null;
  kelly_mult: number;
  max_movie_risk_pct: number;
  last_scan: ScanSummary | null;
}

export interface LiveStrike {
  ticker: string;
  strike: number;
  yes_bid: number;
  yes_ask: number;
  mid_price: number;
  spread: number;
  yes_bid_depth: number;
  yes_ask_depth: number;
  volume: number;
  open_interest: number;
  p_catboost: number;
  p_ridge: number;
  p_ens_mean: number;
  p_ens_std: number;
  mkt_implied_mean: number;
  p_regime_a: number;
  pre_drift_14_7: number;
  best_side: "YES" | "NO";
  taker_cost: number;
  taker_fee: number;
  taker_edge: number;
  maker_cost: number;
  maker_edge: number;
  kelly_full: number;
  kelly_stake_usd: number;
  s3_eligible: boolean;
  reject_reason: string;
}

export interface YouTubeSnapshot {
  video_id: string | null;
  video_title: string | null;
  channel: string | null;
  publish_date: string | null;
  trailer_lead_days: number | null;
  views: number | null;
  likes: number | null;
  like_view_ratio: number | null;
  is_pre_release_pit: boolean;
  scanned_at: string;
}

export interface PaperOrder {
  order_id: string;
  created_at: string;
  scan_id: string;
  event_ticker: string;
  series_ticker: string;
  movie_title: string;
  release_date: string | null;
  close_ts: number | null;
  days_to_close: number | null;
  ticker: string;
  strike: number;
  side: "YES" | "NO";
  model_prob: number;
  market_mid_side: number;
  taker_price: number;
  taker_fee: number;
  taker_eff_cost: number;
  taker_edge: number;
  maker_price: number;
  maker_edge: number;
  kelly_full: number;
  kelly_mult: number;
  stake_frac: number;
  stake_usd: number;
  n_contracts_taker: number;
  n_contracts_maker: number;
  bankroll_at_entry: number;
  embargo_status: string | null;
  status: "OPEN" | "SETTLED_WIN" | "SETTLED_LOSS" | "VOID";
  settled_at: string | null;
  outcome_yes: number | null;
  actual_rt_score: number | null;
  pnl_taker_usd: number | null;
  pnl_maker_usd: number | null;
  realized_roi_taker: number | null;
  realized_roi_maker: number | null;
  sleeve_id?: string;
  available_depth?: number | null;
  requested_qty?: number | null;
  executable_qty?: number | null;
  fill_ratio?: number | null;
  low_depth?: boolean | null;
}

export interface UpcomingEvent {
  event_ticker: string;
  series_ticker: string;
  movie_title: string;
  release_date: string | null;
  close_ts: number | null;
  days_to_close: number | null;
  embargo_status: string;
  critic_review_count?: number;
  rt_score_live?: number | null;
  is_festival_premiere?: number;
  rt_url?: string | null;
  implied_shift_pts: number;
  initial_implied_mean: number | null;
  p_ens_mean: number | null;
  p_ens_std: number | null;
  mkt_implied_mean: number | null;
  model_vs_mkt_pts: number | null;
  n_strikes: number;
  total_volume: number;
  best_signal: LiveStrike | null;
  orders_by_sleeve: Record<string, PaperOrder[]>;
  youtube: YouTubeSnapshot | null;
  strikes: LiveStrike[];
}

export interface OverviewResponse {
  portfolio: PortfolioSummary;
  sleeves?: Record<string, PortfolioSummary>;
  upcoming_events: UpcomingEvent[];
  paper_orders: PaperOrder[];
  snapshot_at: string | null;
  attempted_at: string | null;
}

export interface HistoricalTrade {
  title: string;
  ticker: string;
  event_id: string;
  side: "YES" | "NO";
  strike: number;
  entry_ts: number;
  label_ts: number;
  close_ts: number;
  price: number;
  fee: number;
  qty: number;
  prob: number;
  stake: number;
  pnl: number;
  win: number;
  realized_roi: number;
  equity: number;
}

export interface Scenario {
  horizon: number;
  capital: number;
  strategy: string;
  wins: number;
  n_trades: number;
  ending_equity: number;
  return_pct: number;
  max_dd_pct: number;
  avg_roi_pct: number | null;
}

export interface ResearchSummary {
  run_id: string;
  generated_at: string;
  assumption: string;
  horizon: number;
  capital: number;
  trades: HistoricalTrade[];
  primary: Scenario;
  results: Scenario[];
  comparisons: {horizon: number; control: string; equal: boolean; mean: number; ci: number[]; weeks: number}[];
  stress: (Scenario & {depth: number; slip: number})[];
}

export interface CandlePoint {
  ts: number;
  date: string;
  close: number;
  bid: number | null;
  ask: number | null;
  vol: number;
  oi: number;
}

export interface MarketCandleSeries {
  ticker: string;
  title: string;
  subtitle: string;
  strike: number;
  result: string;
  expiration_value: string | null;
  close_time: string;
  volume: number;
  candles: CandlePoint[];
}
