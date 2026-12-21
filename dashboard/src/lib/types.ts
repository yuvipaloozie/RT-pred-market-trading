export interface ScanSummary {
  scan_id: string;
  scanned_at: string;
  n_events: number;
  n_markets: number;
  n_signals: number;
}

export interface PortfolioSummary {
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
  paper_order: PaperOrder | null;
  youtube: YouTubeSnapshot | null;
  strikes: LiveStrike[];
}

export interface HistoricalEquityPoint {
  idx: number;
  date: string;
  title: string;
  bankroll: number;
  pnl: number;
  win: number;
}

export interface HistoricalSummary {
  n_trades?: number;
  win_rate?: number;
  avg_roi_pct?: number;
  total_pnl_usd?: number;
  max_drawdown_pct?: number;
  equity_curve?: HistoricalEquityPoint[];
}

export interface OverviewResponse {
  portfolio: PortfolioSummary;
  sleeves?: Record<string, PortfolioSummary>;
  upcoming_events: UpcomingEvent[];
  paper_orders: PaperOrder[];
  historical_summary: HistoricalSummary;
}

export interface HistoricalTrade {
  event_id: string;
  movie_id: string;
  ticker: string;
  title: string;
  release_date: string;
  close_ts: number;
  director: string;
  studio: string;
  primary_genre: string;
  strike: number;
  side: "YES" | "NO";
  model_prob: number;
  market_mid_side: number;
  entry_price: number;
  fee: number;
  eff_cost: number;
  edge: number;
  ev_roi: number;
  kelly_full: number;
  stake_frac: number;
  stake_usd: number;
  n_contracts: number;
  entry_horizon_days: number;
  pnl_usd: number;
  realized_roi: number;
  bankroll_after: number;
  drawdown: number;
  win: number;
  actual_score: number | null;
  horizons: Record<string, number>;
  has_candles: boolean;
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

export interface ResearchBaseModel {
  id: string;
  name: string;
  crps: number;
  r: number;
  mae_pts: number;
  rmse_pts: number;
  bias_pts: number;
  roc_auc: number | null;
}

export interface ResearchHorizon {
  horizon: string;
  n_movies: number;
  n_contracts: number;
  bss_pct: number;
  taker_return_pct: number;
  taker_avg_roi_pct: number;
  taker_sharpe: number;
  taker_trades: number;
  maker_return_pct: number;
  maker_sharpe: number;
}

export interface ResearchSummary {
  corpus_size: number;
  n_oos_movies: number;
  n_oos_contracts: number;
  market_t7_crps: number;
  regime_a_t7_auc: number;
  base_rate_models: ResearchBaseModel[];
  horizons: ResearchHorizon[];
  phase3: {
    primary_s3: {
      name: string;
      n_trades: number;
      wins: number;
      losses: number;
      win_rate_pct: number;
      avg_roi_pct: number;
      total_return_pct: number;
      ending_bankroll_usd: number;
      sharpe: number;
      max_dd_pct: number;
      calmar: number;
      p_val_raw: number;
      perm_null_p_val: number;
      slippage_breakeven_cents: number;
    };
    s5_maker: {
      name: string;
      n_trades: number;
      win_rate_pct: number;
      avg_roi_pct: number;
      total_return_pct: number;
      sharpe: number;
      max_dd_pct: number;
    };
    leave_top_k_out: { k: number; mean_roi_pct: number }[];
    slippage_curve: { slip_c: number; mean_roi_pct: number }[];
    year_by_year: {
      year: number;
      n_trades: number;
      win_rate_pct: number;
      avg_roi_pct: number;
      pnl_usd: number;
    }[];
    monte_carlo_2000: {
      label: string;
      median_usd: number;
      p05_usd: number;
      p_profit_pct: number;
      median_dd_pct: number;
      p95_dd_pct: number;
    }[];
    multi_strike_sleeves?: {
      id: string;
      name: string;
      contracts: number;
      win_rate_pct: number;
      total_return_pct: number;
      sharpe: number;
      max_dd_pct: number;
      calmar?: number;
      mc_dd20_pct: number;
      p_val: number;
      p_holm4?: number;
    }[];
    friction_waterfall_cents?: {
      gross_mid_ev: number;
      half_spread_cost: number;
      taker_fee_cost: number;
      net_taker_ev: number;
    };
    implied_75_split?: {
      under_75: {
        n_movies: number;
        mean_error_pts: number;
        overestimated_pct: number;
        taker_roi_pct: number;
        p_val: number;
      };
      over_75: {
        n_movies: number;
        mean_error_pts: number;
        overestimated_pct: number;
        taker_roi_pct: number;
        p_val: number;
      };
    };
  };
}
