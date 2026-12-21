"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { Search, SlidersHorizontal } from "lucide-react";
import type {
  HistoricalSummary,
  HistoricalTrade,
  MarketCandleSeries,
  ResearchSummary,
} from "../lib/types";
import {
  fmtCents,
  fmtCompact,
  fmtPct,
  fmtSignedCents,
  fmtSignedUsd,
  fmtUsd,
} from "../lib/format";

interface HistoricalTradesViewProps {
  trades: HistoricalTrade[];
  historicalSummary: HistoricalSummary;
  research: ResearchSummary | null;
}

type ResearchSubTab = "trades" | "models" | "stress";

export function HistoricalTradesView({
  trades,
  historicalSummary,
  research,
}: HistoricalTradesViewProps) {
  const [subTab, setSubTab] = useState<ResearchSubTab>("trades");
  const [query, setQuery] = useState("");
  const [outcomeFilter, setOutcomeFilter] = useState<"ALL" | "WIN" | "LOSS">("ALL");
  const [sortBy, setSortBy] = useState<"date_desc" | "pnl_desc" | "pnl_asc" | "edge_desc">("date_desc");
  const [showMoreFilters, setShowMoreFilters] = useState(false);
  const [yearFilter, setYearFilter] = useState<string>("ALL");
  const [studioFilter, setStudioFilter] = useState<string>("ALL");
  const [sideFilter, setSideFilter] = useState<"ALL" | "YES" | "NO">("ALL");

  const [selectedTrade, setSelectedTrade] = useState<HistoricalTrade | null>(
    trades[0] || null
  );
  const [candleMarkets, setCandleMarkets] = useState<MarketCandleSeries[]>([]);
  const [activeTicker, setActiveTicker] = useState<string>("");
  const [loadingCandles, setLoadingCandles] = useState(false);

  const years = useMemo(() => {
    const set = new Set<string>();
    for (const t of trades) {
      if (t.release_date && t.release_date.length >= 4) set.add(t.release_date.slice(0, 4));
    }
    return Array.from(set).sort((a, b) => b.localeCompare(a));
  }, [trades]);

  const studios = useMemo(() => {
    const set = new Set<string>();
    for (const t of trades) {
      if (t.studio && t.studio !== "Unknown") set.add(t.studio);
    }
    return Array.from(set).sort((a, b) => a.localeCompare(b));
  }, [trades]);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = trades.filter((t) => {
      if (yearFilter !== "ALL" && !t.release_date.startsWith(yearFilter)) return false;
      if (studioFilter !== "ALL" && t.studio !== studioFilter) return false;
      if (sideFilter !== "ALL" && t.side !== sideFilter) return false;
      if (outcomeFilter === "WIN" && t.win !== 1) return false;
      if (outcomeFilter === "LOSS" && t.win !== 0) return false;
      if (q) {
        const hay = `${t.title} ${t.director} ${t.studio} ${t.event_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    return [...list].sort((a, b) => {
      if (sortBy === "pnl_desc") return b.pnl_usd - a.pnl_usd;
      if (sortBy === "pnl_asc") return a.pnl_usd - b.pnl_usd;
      if (sortBy === "edge_desc") return b.edge - a.edge;
      return b.close_ts - a.close_ts;
    });
  }, [trades, query, yearFilter, studioFilter, sideFilter, outcomeFilter, sortBy]);

  useEffect(() => {
    if (!selectedTrade && filtered.length > 0) setSelectedTrade(filtered[0]);
  }, [filtered, selectedTrade]);

  useEffect(() => {
    if (!selectedTrade) return;
    let cancelled = false;
    setLoadingCandles(true);
    fetch(`/api/candles?event_id=${encodeURIComponent(selectedTrade.event_id)}`)
      .then((r) => r.json())
      .then((data) => {
        if (cancelled) return;
        const mkts: MarketCandleSeries[] = data.markets || [];
        setCandleMarkets(mkts);
        const exact =
          mkts.find((m) => m.ticker === selectedTrade.ticker) ||
          mkts.find((m) => Number(m.strike) === Number(selectedTrade.strike)) ||
          mkts[0];
        setActiveTicker(exact?.ticker || "");
      })
      .catch(() => {
        if (!cancelled) setCandleMarkets([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingCandles(false);
      });
    return () => {
      cancelled = true;
    };
  }, [selectedTrade]);

  const activeSeries = useMemo(() => {
    return candleMarkets.find((m) => m.ticker === activeTicker) || candleMarkets[0] || null;
  }, [candleMarkets, activeTicker]);

  const isViewingTradedStrike =
    selectedTrade &&
    activeSeries &&
    Number(activeSeries.strike) === Number(selectedTrade.strike);

  const chartData = useMemo(() => {
    if (!activeSeries) return [];
    const flipNo = Boolean(isViewingTradedStrike && selectedTrade?.side === "NO");
    return activeSeries.candles.map((c) => {
      const price = flipNo ? Number((1 - c.close).toFixed(4)) : c.close;
      return {
        date: c.date,
        ts: c.ts,
        priceCents: Number((price * 100).toFixed(1)),
        vol: c.vol,
      };
    });
  }, [activeSeries, isViewingTradedStrike, selectedTrade]);

  const entryDate = useMemo(() => {
    if (!selectedTrade || chartData.length === 0) return null;
    const hDays = selectedTrade.entry_horizon_days || 14;
    const targetTs = selectedTrade.close_ts - hDays * 86400;
    let best = chartData[0];
    let bestDiff = Math.abs(best.ts - targetTs);
    for (const pt of chartData) {
      const d = Math.abs(pt.ts - targetTs);
      if (d < bestDiff) {
        best = pt;
        bestDiff = d;
      }
    }
    return best.date;
  }, [selectedTrade, chartData]);

  const equityCurve = useMemo(() => {
    const eq = historicalSummary.equity_curve || [];
    return [
      { date: "Start", bankroll: 10000, title: "Start ($10,000)" },
      ...eq.map((p) => ({ date: p.date.slice(2), bankroll: p.bankroll, title: p.title })),
    ];
  }, [historicalSummary]);

  const s3 = research?.phase3.primary_s3;
  const strokeColor =
    selectedTrade && selectedTrade.win === 1
      ? "var(--positive-bright)"
      : "var(--negative-bright)";

  return (
    <section className="space-y-6">
      {/* Top OOS Backtest Summary Bento (Separated cleanly from $1K Live Paper Desk) */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h1 className="text-[14px] font-medium text-[var(--ink-secondary)]">
                S3 OOS backtest equity ($10,000 start · T-14d · 35–92¢)
              </h1>
              <div className="mt-1.5 flex flex-wrap items-center gap-2.5 tabular-nums">
                <span className="text-[32px] font-semibold tracking-[-0.03em] text-[var(--ink)]">
                  {fmtUsd(10000 + (historicalSummary.total_pnl_usd || 0), 2)}
                </span>
                <span
                  className="rounded-md px-2 py-0.5 text-[12px] font-semibold"
                  style={{ backgroundColor: "var(--lime)", color: "#0a1806" }}
                >
                  {fmtSignedUsd(historicalSummary.total_pnl_usd || 0, 0)} (
                  {historicalSummary.avg_roi_pct !== undefined
                    ? `+${historicalSummary.avg_roi_pct.toFixed(1)}% avg ROI`
                    : "--"}
                  )
                </span>
              </div>
            </div>

            <div className="flex gap-4 text-right text-[12px] tabular-nums">
              <div>
                <div className="text-[var(--ink-muted)]">Win rate</div>
                <div className="font-semibold text-[var(--ink)]">
                  {historicalSummary.win_rate !== undefined
                    ? fmtPct(historicalSummary.win_rate, 1)
                    : "--"}
                </div>
              </div>
              <div>
                <div className="text-[var(--ink-muted)]">Max DD</div>
                <div className="font-semibold text-[var(--ink)]">
                  {historicalSummary.max_drawdown_pct !== undefined
                    ? `${historicalSummary.max_drawdown_pct.toFixed(1)}%`
                    : "--"}
                </div>
              </div>
            </div>
          </div>

          <div className="mt-4 h-[165px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={equityCurve} margin={{ top: 8, right: 8, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="2 3" vertical={false} />
                <XAxis
                  dataKey="date"
                  tick={{ fontSize: 10, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  minTickGap={30}
                />
                <YAxis
                  orientation="right"
                  domain={["auto", "auto"]}
                  tickFormatter={(v) => `$${(Number(v) / 1000).toFixed(1)}k`}
                  tick={{ fontSize: 10, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  width={46}
                />
                <ReferenceLine y={10000} stroke="var(--border-strong)" strokeDasharray="3 4" />
                <Tooltip
                  contentStyle={{
                    backgroundColor: "var(--surface)",
                    borderColor: "var(--border-strong)",
                    borderRadius: "10px",
                    fontSize: "12px",
                    color: "var(--ink)",
                  }}
                  formatter={(v: unknown) => [fmtUsd(Number(v)), "Equity"]}
                  labelFormatter={(_, payload) => payload?.[0]?.payload?.title || ""}
                />
                <Line
                  type="monotone"
                  dataKey="bankroll"
                  stroke="var(--ink)"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right: Validated Phase 3 Primary Sleeve S3 Card + 50-Trade Dot Matrix */}
        <div className="flex flex-col justify-between gap-4 lg:col-span-5">
          <div
            className="rounded-2xl p-5 text-[#0d0f12]"
            style={{ background: "linear-gradient(135deg, #87f0bc 0%, #aef584 100%)" }}
          >
            <div className="flex items-center justify-between text-[12px] font-semibold opacity-80">
              <span>Validated S3 Sleeve (T-14d · 35–92¢)</span>
              <span>{s3 ? `${s3.wins}W–${s3.losses}L` : "40 trades"}</span>
            </div>
            <div className="mt-3 grid grid-cols-4 gap-3 tabular-nums">
              <div>
                <div className="text-[11px] opacity-75">Total Return</div>
                <div className="text-[20px] font-semibold">
                  +{s3?.total_return_pct.toFixed(1) ?? "49.4"}%
                </div>
              </div>
              <div>
                <div className="text-[11px] opacity-75">Sharpe</div>
                <div className="text-[20px] font-semibold">{s3?.sharpe.toFixed(2) ?? "2.13"}</div>
              </div>
              <div>
                <div className="text-[11px] opacity-75">Max DD</div>
                <div className="text-[20px] font-semibold">
                  {s3?.max_dd_pct.toFixed(1) ?? "8.5"}%
                </div>
              </div>
              <div>
                <div className="text-[11px] opacity-75">Slippage BE</div>
                <div className="text-[20px] font-semibold">
                  {s3?.slippage_breakeven_cents.toFixed(0) ?? "16"}¢
                </div>
              </div>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="flex items-center justify-between text-[12px]">
              <span className="font-medium text-[var(--ink-secondary)]">
                {trades.length} S3 OOS trade outcomes (hover for film)
              </span>
              <span className="tabular-nums text-[var(--ink-muted)]">
                {research?.corpus_size.toLocaleString() ?? "2,323"} PIT corpus
              </span>
            </div>
            <div className="mt-3 flex flex-wrap gap-1.5">
              {trades.slice(0, 50).map((t) => (
                <button
                  key={`${t.event_id}-${t.strike}`}
                  type="button"
                  onClick={() => {
                    setSubTab("trades");
                    setSelectedTrade(t);
                  }}
                  title={`${t.title} (${t.side} >${t.strike}%): ${fmtSignedUsd(t.pnl_usd)}`}
                  className="h-3 w-3 rounded-full transition-transform hover:scale-125"
                  style={{
                    backgroundColor:
                      t.win === 1 ? "var(--lime)" : "var(--negative-bright)",
                  }}
                />
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Sub-Tabs for Progressive Disclosure (Notebooks 2 & 3 + Trade Candles) */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3">
        <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5">
          {(
            [
              { id: "trades", label: `Trades & Candles (${trades.length})` },
              { id: "models", label: "Model & Horizon Audit" },
              { id: "stress", label: "Stress Tests & Monte Carlo" },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSubTab(tab.id)}
              className={`rounded-md px-3.5 py-1.5 text-[12px] font-medium transition-colors ${
                subTab === tab.id
                  ? "bg-[#0d0f12] text-white dark:bg-white dark:text-[#0d0f12]"
                  : "text-[var(--ink-secondary)] hover:text-[var(--ink)]"
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>

        {/* Streamlined 3-control toolbar for Trades tab */}
        {subTab === "trades" && (
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Search film..."
                className="h-8 w-40 rounded-lg border border-[var(--border)] bg-[var(--surface)] pl-8 pr-2.5 text-[12px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] focus:outline-none"
              />
            </div>

            <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5 text-[12px]">
              {(["ALL", "WIN", "LOSS"] as const).map((o) => (
                <button
                  key={o}
                  type="button"
                  onClick={() => setOutcomeFilter(o)}
                  className={`rounded-md px-2.5 py-1 font-medium transition-colors ${
                    outcomeFilter === o
                      ? "bg-[#0d0f12] text-white dark:bg-white dark:text-[#0d0f12]"
                      : "text-[var(--ink-secondary)]"
                  }`}
                >
                  {o === "ALL" ? "All" : o === "WIN" ? "Won" : "Lost"}
                </button>
              ))}
            </div>

            <select
              aria-label="Sort historical trades"
              value={sortBy}
              onChange={(e) =>
                setSortBy(e.target.value as "date_desc" | "pnl_desc" | "pnl_asc" | "edge_desc")
              }
              className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 text-[12px] font-medium text-[var(--ink)] focus:outline-none"
            >
              <option value="date_desc">Sort: Recent</option>
              <option value="pnl_desc">Sort: Top profit</option>
              <option value="pnl_asc">Sort: Worst loss</option>
              <option value="edge_desc">Sort: Top edge</option>
            </select>

            <button
              type="button"
              onClick={() => setShowMoreFilters((v) => !v)}
              className={`inline-flex h-8 items-center gap-1.5 rounded-lg border px-2.5 text-[12px] font-medium ${
                showMoreFilters || yearFilter !== "ALL" || studioFilter !== "ALL" || sideFilter !== "ALL"
                  ? "border-[var(--ink)] bg-[var(--surface-subtle)] text-[var(--ink)]"
                  : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)]"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>Filters</span>
            </button>
          </div>
        )}
      </div>

      {/* Collapsible Secondary Filters (Year, Studio, Side) */}
      {subTab === "trades" && showMoreFilters && (
        <div className="flex flex-wrap items-center gap-2 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-3">
          <select
            aria-label="Filter by year"
            value={yearFilter}
            onChange={(e) => setYearFilter(e.target.value)}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] text-[var(--ink)]"
          >
            <option value="ALL">All years</option>
            {years.map((y) => (
              <option key={y} value={y}>
                {y}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter by studio"
            value={studioFilter}
            onChange={(e) => setStudioFilter(e.target.value)}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] text-[var(--ink)]"
          >
            <option value="ALL">All studios</option>
            {studios.map((s) => (
              <option key={s} value={s}>
                {s}
              </option>
            ))}
          </select>
          <select
            aria-label="Filter by side"
            value={sideFilter}
            onChange={(e) => setSideFilter(e.target.value as "ALL" | "YES" | "NO")}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] text-[var(--ink)]"
          >
            <option value="ALL">All sides</option>
            <option value="NO">NO only</option>
            <option value="YES">YES only</option>
          </select>
          {(yearFilter !== "ALL" || studioFilter !== "ALL" || sideFilter !== "ALL") && (
            <button
              type="button"
              onClick={() => {
                setYearFilter("ALL");
                setStudioFilter("ALL");
                setSideFilter("ALL");
              }}
              className="text-[12px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)]"
            >
              Reset
            </button>
          )}
        </div>
      )}

      {/* SUB-TAB 1: Trades & Strike Price Movement Candles */}
      {subTab === "trades" && (
        <div className="space-y-5">
          {selectedTrade && (
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
              <div className="flex flex-wrap items-start justify-between gap-4">
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-[18px] font-semibold tracking-[-0.02em] text-[var(--ink)]">
                      {selectedTrade.title}
                    </h3>
                    <span
                      className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                        selectedTrade.side === "NO"
                          ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                          : "bg-[var(--positive-bg)] text-[var(--positive)]"
                      }`}
                    >
                      {selectedTrade.side} &gt;{selectedTrade.strike}%
                    </span>
                    <span className="text-[12px] font-medium text-[var(--ink-secondary)] tabular-nums">
                      Final RT {selectedTrade.actual_score ?? "--"}%
                    </span>
                  </div>
                  <p className="mt-0.5 text-[12px] text-[var(--ink-muted)]">
                    {selectedTrade.studio} · {selectedTrade.director} · {selectedTrade.release_date}
                  </p>
                </div>

                <div className="flex flex-wrap gap-5 text-right tabular-nums">
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      Entry (T-{selectedTrade.entry_horizon_days || 14}d)
                    </div>
                    <div className="text-[15px] font-semibold text-[var(--ink)]">
                      {fmtCents(selectedTrade.entry_price)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Buy Size</div>
                    <div className="text-[15px] font-semibold text-[var(--ink)]">
                      {fmtUsd(selectedTrade.stake_usd, 0)}{" "}
                      <span className="text-[12px] font-normal text-[var(--ink-secondary)]">
                        ({selectedTrade.n_contracts.toFixed(0)}x)
                      </span>
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Edge</div>
                    <div className="text-[15px] font-semibold text-[var(--positive)]">
                      {fmtSignedCents(selectedTrade.edge)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">PnL</div>
                    <div
                      className="text-[15px] font-semibold"
                      style={{
                        color:
                          selectedTrade.pnl_usd >= 0
                            ? "var(--positive)"
                            : "var(--negative)",
                      }}
                    >
                      {fmtSignedUsd(selectedTrade.pnl_usd)}
                    </div>
                  </div>
                </div>
              </div>

              {candleMarkets.length > 0 && (
                <div className="mt-3 flex flex-wrap items-center gap-1.5">
                  {candleMarkets.map((m) => {
                    const isActive = m.ticker === activeSeries?.ticker;
                    const isTraded = Number(m.strike) === Number(selectedTrade.strike);
                    return (
                      <button
                        key={m.ticker}
                        type="button"
                        onClick={() => setActiveTicker(m.ticker)}
                        className={`rounded-md border px-2.5 py-1 text-[11px] font-medium tabular-nums transition-colors ${
                          isActive
                            ? "border-[#0d0f12] bg-[#0d0f12] text-white dark:border-white dark:bg-white dark:text-[#0d0f12]"
                            : "border-[var(--border)] bg-[var(--surface-subtle)] text-[var(--ink-secondary)] hover:text-[var(--ink)]"
                        }`}
                      >
                        &gt;{m.strike}%{isTraded ? " · traded" : ""}
                      </button>
                    );
                  })}
                </div>
              )}

              <div className="mt-3 h-[215px] w-full rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)]/40 p-2.5">
                {loadingCandles ? (
                  <div className="flex h-full items-center justify-center text-[13px] text-[var(--ink-muted)]">
                    Loading daily candles...
                  </div>
                ) : chartData.length === 0 ? (
                  <div className="flex h-full items-center justify-center text-[13px] text-[var(--ink-muted)]">
                    No daily candlestick history for {selectedTrade.event_id}.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={chartData} margin={{ top: 20, right: 16, left: 0, bottom: 0 }}>
                      <defs>
                        <linearGradient id="rtqCandleFill" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="0%" stopColor={strokeColor} stopOpacity={0.22} />
                          <stop offset="100%" stopColor={strokeColor} stopOpacity={0.0} />
                        </linearGradient>
                      </defs>
                      <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="2 3" vertical={false} />
                      <XAxis
                        dataKey="date"
                        tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                        tickLine={false}
                        axisLine={false}
                        minTickGap={28}
                      />
                      <YAxis
                        domain={[0, 100]}
                        tickFormatter={(v) => `${v}¢`}
                        tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                        tickLine={false}
                        axisLine={false}
                        width={38}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--surface)",
                          borderColor: "var(--border-strong)",
                          borderRadius: "10px",
                          fontSize: "12px",
                          color: "var(--ink)",
                        }}
                        formatter={(val: unknown) => [
                          `${val}¢`,
                          isViewingTradedStrike ? `${selectedTrade.side} price` : "YES price",
                        ]}
                        labelFormatter={(lbl, payload) => {
                          const pt = payload?.[0]?.payload;
                          return pt ? `${lbl} · Vol ${fmtCompact(pt.vol)}` : String(lbl);
                        }}
                      />
                      {isViewingTradedStrike && (
                        <ReferenceLine
                          y={Number((selectedTrade.entry_price * 100).toFixed(1))}
                          stroke="var(--ink)"
                          strokeDasharray="4 4"
                          label={{
                            value: `Entry ${fmtCents(selectedTrade.entry_price)}`,
                            position: "insideTopRight",
                            fill: "var(--ink-secondary)",
                            fontSize: 11,
                          }}
                        />
                      )}
                      {entryDate && (
                        <ReferenceLine
                          x={entryDate}
                          stroke="var(--border-strong)"
                          strokeDasharray="3 3"
                          label={{
                            value: `T-${selectedTrade.entry_horizon_days || 14}d`,
                            position: "insideTopLeft",
                            fill: "var(--ink-secondary)",
                            fontSize: 11,
                          }}
                        />
                      )}
                      <Area
                        type="monotone"
                        dataKey="priceCents"
                        stroke={strokeColor}
                        strokeWidth={2}
                        fill="url(#rtqCandleFill)"
                        isAnimationActive={false}
                      />
                    </AreaChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          )}

          <div className="overflow-x-auto rounded-2xl border border-[var(--border)] bg-[var(--surface)]">
            <table className="w-full min-w-[860px] text-left text-[13px]">
              <thead>
                <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-[11px] font-medium text-[var(--ink-muted)]">
                  <th className="py-3 pl-4 pr-3">Film / Date</th>
                  <th className="py-3 px-2">Contract</th>
                  <th className="py-3 px-2">Entry (T-d)</th>
                  <th className="py-3 px-2">Buy Size</th>
                  <th className="py-3 px-2">Edge</th>
                  <th className="py-3 px-2">T-14 / T-7 / T-1</th>
                  <th className="py-3 px-2">Final RT</th>
                  <th className="py-3 pl-2 pr-4 text-right">PnL</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[var(--border)] tabular-nums">
                {filtered.map((t) => {
                  const isSelected =
                    selectedTrade?.event_id === t.event_id &&
                    selectedTrade?.strike === t.strike;
                  return (
                    <tr
                      key={`${t.event_id}-${t.strike}`}
                      onClick={() => setSelectedTrade(t)}
                      style={
                        isSelected
                          ? { backgroundColor: "var(--positive-bg)" }
                          : undefined
                      }
                      className="cursor-pointer transition-colors hover:bg-[var(--surface-subtle)]"
                    >
                      <td className="py-3 pl-4 pr-3">
                        <div className="font-semibold text-[var(--ink)]">{t.title}</div>
                        <div className="text-[11px] text-[var(--ink-muted)]">
                          {t.release_date} · {t.studio}
                        </div>
                      </td>
                      <td className="py-3 px-2">
                        <span
                          className={`rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                            t.side === "NO"
                              ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                              : "bg-[var(--positive-bg)] text-[var(--positive)]"
                          }`}
                        >
                          {t.side} &gt;{t.strike}%
                        </span>
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--ink)]">
                        {fmtCents(t.entry_price)}{" "}
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          (T-{t.entry_horizon_days || 14}d)
                        </span>
                      </td>
                      <td className="py-3 px-2 text-[var(--ink-secondary)]">
                        <span className="font-medium text-[var(--ink)]">
                          {fmtUsd(t.stake_usd, 0)}
                        </span>{" "}
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          ({t.n_contracts.toFixed(0)}x)
                        </span>
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--positive)]">
                        {fmtSignedCents(t.edge)}
                      </td>
                      <td className="py-3 px-2 text-[12px] text-[var(--ink-secondary)]">
                        {t.horizons?.t14 !== undefined ? fmtCents(t.horizons.t14, 0) : "--"} /{" "}
                        {t.horizons?.t7 !== undefined ? fmtCents(t.horizons.t7, 0) : "--"} /{" "}
                        {t.horizons?.t1 !== undefined ? fmtCents(t.horizons.t1, 0) : "--"}
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--ink)]">
                        {t.actual_score !== null ? `${t.actual_score}%` : "--"}
                      </td>
                      <td className="py-3 pl-2 pr-4 text-right">
                        <div
                          className="font-semibold"
                          style={{
                            color: t.pnl_usd >= 0 ? "var(--positive)" : "var(--negative)",
                          }}
                        >
                          {fmtSignedUsd(t.pnl_usd)}
                        </div>
                        <div className="text-[11px] text-[var(--ink-muted)]">
                          {t.realized_roi >= 0 ? "+" : ""}
                          {fmtPct(t.realized_roi, 1)}
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* SUB-TAB 2: Notebook 2 — Base-Rate Model Benchmark & Regime A Horizon Sweep */}
      {subTab === "models" && research && (
        <div className="space-y-6">
          {/* Interactive Notebook 2 Plots: CRPS Benchmark + Horizon Decay Cliff */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Plot 1: Base-Rate Model CRPS vs Market T-7d CDF */}
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  Distributional accuracy (CRPS ↓ vs. Kalshi crowd)
                </h3>
                <span className="text-[11px] text-[var(--ink-muted)] tabular-nums">
                  Lower is better
                </span>
              </div>
              <div className="mt-4 h-[230px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={research.base_rate_models}
                    layout="vertical"
                    margin={{ top: 4, right: 20, left: 4, bottom: 0 }}
                  >
                    <CartesianGrid
                      stroke="var(--chart-grid)"
                      strokeDasharray="2 3"
                      horizontal={false}
                    />
                    <XAxis
                      type="number"
                      domain={[0, 16]}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={118}
                      tick={{ fontSize: 11, fill: "var(--ink-secondary)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <ReferenceLine
                      x={research.market_t7_crps}
                      stroke="var(--ink)"
                      strokeDasharray="4 4"
                      label={{
                        value: `Market ${research.market_t7_crps.toFixed(1)}`,
                        position: "insideTopRight",
                        fill: "var(--ink)",
                        fontSize: 10,
                      }}
                    />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border-strong)",
                        borderRadius: "10px",
                        fontSize: "12px",
                        color: "var(--ink)",
                      }}
                      formatter={(v: unknown) => [Number(v).toFixed(2), "CRPS"]}
                    />
                    <Bar dataKey="crps" radius={[0, 6, 6, 0]} barSize={16}>
                      {research.base_rate_models.map((m, idx) => (
                        <Cell
                          key={m.id}
                          fill={idx === 0 ? "var(--lime)" : idx === 1 ? "var(--mint)" : "var(--border-strong)"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Plot 2: Regime A Horizon Sweep — BSS & Taker Return Cliff at T-5d */}
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  Pre-embargo alpha cliff (BSS % by horizon)
                </h3>
                <span className="text-[11px] text-[var(--ink-muted)] tabular-nums">
                  Embargo leaks at T-5d
                </span>
              </div>
              <div className="mt-4 h-[230px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={research.horizons}
                    margin={{ top: 12, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid
                      stroke="var(--chart-grid)"
                      strokeDasharray="2 3"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="horizon"
                      tick={{ fontSize: 11, fill: "var(--ink-secondary)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <YAxis
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <ReferenceLine y={0} stroke="var(--border-strong)" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border-strong)",
                        borderRadius: "10px",
                        fontSize: "12px",
                        color: "var(--ink)",
                      }}
                      formatter={(v: unknown) => [
                        `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`,
                        "Brier Skill Score",
                      ]}
                    />
                    <Bar dataKey="bss_pct" radius={[6, 6, 0, 0]} barSize={32}>
                      {research.horizons.map((h) => (
                        <Cell
                          key={h.horizon}
                          fill={h.bss_pct >= 0 ? "var(--lime)" : "var(--negative-bright)"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-7">
            <div className="flex items-center justify-between">
              <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                Base-rate model benchmark ({research.n_oos_movies} OOS films)
              </h3>
              <span className="text-[12px] text-[var(--ink-muted)] tabular-nums">
                Market T-7d CRPS: {research.market_t7_crps.toFixed(2)}
              </span>
            </div>

            <div className="mt-4 overflow-x-auto">
              <table className="w-full text-left text-[12px]">
                <thead>
                  <tr className="border-b border-[var(--border)] text-[11px] font-medium text-[var(--ink-muted)]">
                    <th className="py-2 pr-3">Model</th>
                    <th className="py-2 px-2">CRPS ↓</th>
                    <th className="py-2 px-2">Corr (r) ↑</th>
                    <th className="py-2 px-2">MAE pts</th>
                    <th className="py-2 pl-2 text-right">Fresh AUC ↑</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[var(--border)] tabular-nums">
                  {research.base_rate_models.map((m, idx) => (
                    <tr
                      key={m.id}
                      style={
                        idx === 0 ? { backgroundColor: "var(--positive-bg)" } : undefined
                      }
                    >
                      <td className="py-2.5 pr-3 font-medium text-[var(--ink)]">{m.name}</td>
                      <td className="py-2.5 px-2 font-semibold text-[var(--ink)]">
                        {m.crps.toFixed(2)}
                      </td>
                      <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                        {m.r.toFixed(3)}
                      </td>
                      <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                        {m.mae_pts.toFixed(1)}
                      </td>
                      <td className="py-2.5 pl-2 text-right font-medium text-[var(--ink)]">
                        {m.roc_auc !== null ? m.roc_auc.toFixed(3) : "--"}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-5">
            <div className="flex items-center justify-between">
              <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                Regime A horizon sweep
              </h3>
              <span className="text-[12px] text-[var(--ink-muted)] tabular-nums">
                T-7d AUC {research.regime_a_t7_auc.toFixed(3)}
              </span>
            </div>

            <div className="mt-4 space-y-3">
              {research.horizons.map((h) => {
                const pos = h.bss_pct >= 0;
                return (
                  <div
                    key={h.horizon}
                    className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5 tabular-nums"
                  >
                    <div className="flex items-center justify-between">
                      <span className="text-[14px] font-semibold text-[var(--ink)]">
                        {h.horizon}
                      </span>
                      <span
                        className="rounded px-2 py-0.5 text-[11px] font-semibold"
                        style={{
                          backgroundColor: pos ? "var(--lime)" : "var(--negative-bg)",
                          color: pos ? "#0a1806" : "var(--negative)",
                        }}
                      >
                        BSS {pos ? "+" : ""}
                        {h.bss_pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-2 grid grid-cols-3 gap-2 text-[12px]">
                      <div>
                        <div className="text-[10px] text-[var(--ink-muted)]">Taker Return</div>
                        <div
                          className="font-semibold"
                          style={{
                            color:
                              h.taker_return_pct >= 0
                                ? "var(--positive)"
                                : "var(--negative)",
                          }}
                        >
                          {h.taker_return_pct >= 0 ? "+" : ""}
                          {h.taker_return_pct.toFixed(1)}%
                        </div>
                      </div>
                      <div>
                        <div className="text-[10px] text-[var(--ink-muted)]">Maker Return</div>
                        <div className="font-semibold text-[var(--ink)]">
                          {h.maker_return_pct >= 0 ? "+" : ""}
                          {h.maker_return_pct.toFixed(1)}%
                        </div>
                      </div>
                      <div className="text-right">
                        <div className="text-[10px] text-[var(--ink-muted)]">Taker Sharpe</div>
                        <div className="font-semibold text-[var(--ink)]">
                          {h.taker_sharpe.toFixed(2)}
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
          </div>
        </div>
      )}

      {/* SUB-TAB 3: Notebook 3 — Multi-Strike Sleeves, Friction Waterfall & Stress Tests */}
      {subTab === "stress" && research && (
        <div className="space-y-6">
          {/* Multi-Strike & Concurrent Sleeves Comparison (Notebook 3, Section 05b) */}
          {research.phase3.multi_strike_sleeves && (
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  S3-Pure multi-strike sleeves vs. unfiltered baseline
                </h3>
                <span className="text-[12px] text-[var(--ink-muted)]">
                  35–92¢ · Edge &ge; 3¢ · Non-festival purity
                </span>
              </div>
              <div className="mt-4 overflow-x-auto">
                <table className="w-full min-w-[760px] text-left text-[12px]">
                  <thead>
                    <tr className="border-b border-[var(--border)] text-[11px] font-medium text-[var(--ink-muted)]">
                      <th className="py-2 pr-3">Sleeve</th>
                      <th className="py-2 px-2">Contracts</th>
                      <th className="py-2 px-2">Win Rate</th>
                      <th className="py-2 px-2">Total Return</th>
                      <th className="py-2 px-2">Sharpe</th>
                      <th className="py-2 px-2">Max DD</th>
                      <th className="py-2 px-2">Calmar</th>
                      <th className="py-2 pl-2 text-right">Holm-4 p</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[var(--border)] tabular-nums">
                    {research.phase3.multi_strike_sleeves.map((sl) => {
                      const isLivePrimary = sl.id === "S3_PURE_2STRIKE";
                      const isLiveShadow = sl.id === "S3_PURE_1STRIKE";
                      return (
                        <tr
                          key={sl.id}
                          style={
                            isLivePrimary
                              ? { backgroundColor: "var(--positive-bg)" }
                              : undefined
                          }
                        >
                          <td className="py-2.5 pr-3 font-medium text-[var(--ink)]">
                            {sl.name}
                            {isLivePrimary && (
                              <span className="ml-2 rounded bg-[#0d0f12] px-1.5 py-0.5 text-[10px] font-semibold text-[#96ed6b] dark:bg-white dark:text-[#0d0f12]">
                                Live Primary
                              </span>
                            )}
                            {isLiveShadow && (
                              <span className="ml-2 rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-secondary)]">
                                Shadow
                              </span>
                            )}
                          </td>
                          <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                            {sl.contracts}
                          </td>
                          <td className="py-2.5 px-2 text-[var(--ink)]">
                            {sl.win_rate_pct.toFixed(1)}%
                          </td>
                          <td className="py-2.5 px-2 font-semibold text-[var(--positive)]">
                            +{sl.total_return_pct.toFixed(1)}%
                          </td>
                          <td className="py-2.5 px-2 font-semibold text-[var(--ink)]">
                            {sl.sharpe.toFixed(2)}
                          </td>
                          <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                            {sl.max_dd_pct.toFixed(2)}%
                          </td>
                          <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                            {sl.calmar !== undefined ? sl.calmar.toFixed(2) : "--"}
                          </td>
                          <td className="py-2.5 pl-2 text-right font-medium text-[var(--ink)]">
                            {(sl.p_holm4 ?? sl.p_val).toFixed(3)}
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Execution Friction Waterfall + Implied <75% Nonlinear Split */}
          {/* Notebook 3 Core Stress Plots: Slippage Breakeven Curve + Multi-Strike Sharpe vs MaxDD */}
          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Adverse Slippage Breakeven Curve */}
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
              <div className="flex items-center justify-between gap-2">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  Adverse slippage breakeven curve (S3 T-14d)
                </h3>
                <span
                  className="rounded px-2 py-0.5 text-[11px] font-semibold tabular-nums"
                  style={{ backgroundColor: "var(--lime)", color: "#0a1806" }}
                >
                  Breakeven +{research.phase3.primary_s3.slippage_breakeven_cents.toFixed(0)}¢
                </span>
              </div>
              <div className="mt-4 h-[210px] w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={research.phase3.slippage_curve}
                    margin={{ top: 10, right: 12, left: -12, bottom: 0 }}
                  >
                    <defs>
                      <linearGradient id="rtqSlipFill" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="0%" stopColor="var(--lime)" stopOpacity={0.35} />
                        <stop offset="100%" stopColor="var(--lime)" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid
                      stroke="var(--chart-grid)"
                      strokeDasharray="2 3"
                      vertical={false}
                    />
                    <XAxis
                      dataKey="slip_c"
                      tickFormatter={(v) => `+${v}¢`}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <YAxis
                      tickFormatter={(v) => `${v}%`}
                      tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                      tickLine={false}
                      axisLine={false}
                    />
                    <ReferenceLine y={0} stroke="var(--border-strong)" strokeDasharray="3 3" />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: "var(--surface)",
                        borderColor: "var(--border-strong)",
                        borderRadius: "10px",
                        fontSize: "12px",
                        color: "var(--ink)",
                      }}
                      formatter={(v: unknown) => [
                        `${Number(v) >= 0 ? "+" : ""}${Number(v).toFixed(2)}%`,
                        "Mean ROI",
                      ]}
                      labelFormatter={(s) => `+${s}¢ extra adverse slippage`}
                    />
                    <Area
                      type="monotone"
                      dataKey="mean_roi_pct"
                      stroke="var(--ink)"
                      strokeWidth={2}
                      fill="url(#rtqSlipFill)"
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            {/* Multi-Strike & Sleeve Sharpe Comparison Chart */}
            {research.phase3.multi_strike_sleeves && (
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
                <div className="flex items-center justify-between gap-2">
                  <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                    Sleeve Sharpe comparison (Compounded)
                  </h3>
                  <span className="text-[11px] text-[var(--ink-muted)]">
                    Higher is better
                  </span>
                </div>
                <div className="mt-4 h-[210px] w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart
                      data={research.phase3.multi_strike_sleeves.map((sl) => ({
                        shortName:
                          sl.id === "S3_PURE_2STRIKE"
                            ? "Pure 2-Strk T14"
                            : sl.id === "S3_PURE_1STRIKE"
                              ? "Pure 1-Strk T14"
                              : sl.id === "S3_PURE_2STRIKE_T7"
                                ? "Pure 2-Strk T7"
                                : sl.id === "S3_PURE_1STRIKE_T7"
                                  ? "Pure 1-Strk T7"
                                  : "All Listed T14",
                        sharpe: sl.sharpe,
                        maxDd: sl.max_dd_pct,
                        id: sl.id,
                      }))}
                      margin={{ top: 10, right: 12, left: -14, bottom: 0 }}
                    >
                      <CartesianGrid
                        stroke="var(--chart-grid)"
                        strokeDasharray="2 3"
                        vertical={false}
                      />
                      <XAxis
                        dataKey="shortName"
                        tick={{ fontSize: 11, fill: "var(--ink-secondary)" }}
                        tickLine={false}
                        axisLine={false}
                      />
                      <YAxis
                        domain={[0, 3.5]}
                        tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                        tickLine={false}
                        axisLine={false}
                      />
                      <Tooltip
                        contentStyle={{
                          backgroundColor: "var(--surface)",
                          borderColor: "var(--border-strong)",
                          borderRadius: "10px",
                          fontSize: "12px",
                          color: "var(--ink)",
                        }}
                        formatter={(v: unknown, _n: unknown, item: { payload?: { maxDd?: number } }) => [
                          `${Number(v).toFixed(2)} (MaxDD ${item?.payload?.maxDd?.toFixed(1)}%)`,
                          "Compounded Sharpe",
                        ]}
                      />
                      <Bar dataKey="sharpe" radius={[6, 6, 0, 0]} barSize={32}>
                        {research.phase3.multi_strike_sleeves.map((sl) => (
                          <Cell
                            key={sl.id}
                            fill={
                              sl.id === "S3_PURE_2STRIKE"
                                ? "var(--lime)"
                                : sl.id === "S3_PURE_1STRIKE"
                                  ? "var(--mint)"
                                  : "var(--border-strong)"
                            }
                          />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {research.phase3.friction_waterfall_cents && (
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  Execution friction waterfall (¢ / $1 contract)
                </h3>
                <div className="mt-4 grid grid-cols-4 gap-3 tabular-nums">
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--ink-muted)]">Gross Mid EV</div>
                    <div className="mt-1 text-[18px] font-semibold text-[var(--positive)]">
                      +{research.phase3.friction_waterfall_cents.gross_mid_ev.toFixed(2)}¢
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--ink-muted)]">Half-Spread</div>
                    <div className="mt-1 text-[18px] font-semibold text-[var(--negative)]">
                      {research.phase3.friction_waterfall_cents.half_spread_cost.toFixed(2)}¢
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3">
                    <div className="text-[11px] text-[var(--ink-muted)]">Kalshi Fee</div>
                    <div className="mt-1 text-[18px] font-semibold text-[var(--negative)]">
                      {research.phase3.friction_waterfall_cents.taker_fee_cost.toFixed(2)}¢
                    </div>
                  </div>
                  <div
                    className="rounded-xl p-3 text-[#0d0f12]"
                    style={{ backgroundColor: "var(--lime)" }}
                  >
                    <div className="text-[11px] font-medium opacity-80">Net Taker EV</div>
                    <div className="mt-1 text-[18px] font-semibold">
                      +{research.phase3.friction_waterfall_cents.net_taker_ev.toFixed(2)}¢
                    </div>
                  </div>
                </div>
              </div>
            )}

            {research.phase3.implied_75_split && (
              <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
                <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                  Implied-score asymmetry (T-7d · &lt;75% vs. &ge;75%)
                </h3>
                <div className="mt-4 grid grid-cols-2 gap-3 tabular-nums">
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5">
                    <div className="flex items-center justify-between text-[12px]">
                      <span className="font-semibold text-[var(--ink)]">Implied &lt; 75%</span>
                      <span className="text-[var(--ink-muted)]">
                        n={research.phase3.implied_75_split.under_75.n_movies}
                      </span>
                    </div>
                    <div className="mt-1.5 text-[20px] font-semibold text-[var(--positive)]">
                      +{research.phase3.implied_75_split.under_75.taker_roi_pct.toFixed(1)}% ROI
                    </div>
                    <div className="mt-1 text-[11px] text-[var(--ink-secondary)]">
                      {research.phase3.implied_75_split.under_75.mean_error_pts.toFixed(1)} pts error · p={research.phase3.implied_75_split.under_75.p_val.toFixed(3)}
                    </div>
                  </div>
                  <div className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5">
                    <div className="flex items-center justify-between text-[12px]">
                      <span className="font-semibold text-[var(--ink)]">Implied &ge; 75%</span>
                      <span className="text-[var(--ink-muted)]">
                        n={research.phase3.implied_75_split.over_75.n_movies}
                      </span>
                    </div>
                    <div className="mt-1.5 text-[20px] font-semibold text-[var(--negative)]">
                      {research.phase3.implied_75_split.over_75.taker_roi_pct.toFixed(1)}% ROI
                    </div>
                    <div className="mt-1 text-[11px] text-[var(--ink-secondary)]">
                      +{research.phase3.implied_75_split.over_75.mean_error_pts.toFixed(1)} pts error · p={research.phase3.implied_75_split.over_75.p_val.toFixed(3)}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Leave-Top-K-Out Bar Chart */}
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-6">
            <div className="flex items-center justify-between">
              <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                Leave-top-K winners out (S3 T-14d)
              </h3>
              <span className="text-[12px] text-[var(--ink-muted)]">
                Null p &lt; 0.0001
              </span>
            </div>
            <div className="mt-4 h-[200px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={research.phase3.leave_top_k_out}
                  margin={{ top: 8, right: 8, left: -14, bottom: 0 }}
                >
                  <CartesianGrid stroke="var(--chart-grid)" strokeDasharray="2 3" vertical={false} />
                  <XAxis
                    dataKey="k"
                    tickFormatter={(v) => `-${v}`}
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <YAxis
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: "var(--surface)",
                      borderColor: "var(--border-strong)",
                      borderRadius: "10px",
                      fontSize: "12px",
                      color: "var(--ink)",
                    }}
                    formatter={(v: unknown) => [`+${Number(v).toFixed(2)}%`, "Mean ROI"]}
                    labelFormatter={(k) => `Dropping top ${k} winners`}
                  />
                  <Bar dataKey="mean_roi_pct" radius={[6, 6, 0, 0]}>
                    {research.phase3.leave_top_k_out.map((pt) => (
                      <Cell key={pt.k} fill="var(--lime)" />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Year-by-Year + Monte Carlo */}
          <div className="flex flex-col gap-5 lg:col-span-6">
            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
              <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                Year-by-year stability (S3 T-14d)
              </h3>
              <div className="mt-3 grid grid-cols-3 gap-3 tabular-nums">
                {research.phase3.year_by_year.map((yr) => (
                  <div
                    key={yr.year}
                    className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3"
                  >
                    <div className="text-[12px] font-semibold text-[var(--ink)]">
                      {yr.year}{" "}
                      <span className="font-normal text-[var(--ink-muted)]">({yr.n_trades})</span>
                    </div>
                    <div className="mt-1 text-[18px] font-semibold text-[var(--positive)]">
                      +{yr.avg_roi_pct.toFixed(1)}%
                    </div>
                    <div className="mt-0.5 text-[11px] text-[var(--ink-secondary)]">
                      {yr.win_rate_pct.toFixed(0)}% win · +{fmtUsd(yr.pnl_usd, 0)}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
              <h3 className="text-[15px] font-semibold text-[var(--ink)]">
                2,000-sim hierarchical Monte Carlo (100-trade horizon)
              </h3>
              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 tabular-nums">
                {research.phase3.monte_carlo_2000.map((mc, i) => (
                  <div
                    key={mc.label}
                    className="rounded-xl border border-[var(--border)] bg-[var(--surface-subtle)] p-3.5"
                    style={i === 0 ? { borderColor: "var(--lime)" } : undefined}
                  >
                    <div className="text-[12px] font-semibold text-[var(--ink)]">{mc.label}</div>
                    <div className="mt-2 flex items-baseline justify-between">
                      <span className="text-[11px] text-[var(--ink-muted)]">Median equity</span>
                      <span className="text-[16px] font-semibold text-[var(--ink)]">
                        {fmtUsd(mc.median_usd, 0)}
                      </span>
                    </div>
                    <div className="mt-1 flex items-baseline justify-between text-[12px]">
                      <span className="text-[var(--ink-muted)]">P(profit)</span>
                      <span className="font-semibold text-[var(--positive)]">
                        {mc.p_profit_pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="mt-1 flex items-baseline justify-between text-[12px]">
                      <span className="text-[var(--ink-muted)]">Median / P95 DD</span>
                      <span className="text-[var(--ink-secondary)]">
                        {mc.median_dd_pct.toFixed(1)}% / {mc.p95_dd_pct.toFixed(1)}%
                      </span>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
          </div>
        </div>
      )}
    </section>
  );
}
