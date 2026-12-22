"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  CartesianGrid,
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


const date = (ts: number) => new Date(ts * 1000).toISOString().slice(0, 10);
const edge = (t: HistoricalTrade) => t.prob - t.price - t.fee;

export function HistoricalTradesView({ research }: { research: ResearchSummary }) {
  const { primary, capital, horizon, trades } = research;
  const [compareCapital, setCompareCapital] = useState(capital);
  const [query, setQuery] = useState("");
  const [outcomeFilter, setOutcomeFilter] = useState<"ALL" | "WIN" | "LOSS">("ALL");
  const [sortBy, setSortBy] = useState<"date_desc" | "pnl_desc" | "pnl_asc" | "edge_desc">("date_desc");
  const [showMoreFilters, setShowMoreFilters] = useState(false);
  const [yearFilter, setYearFilter] = useState<string>("ALL");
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
      if (date(t.close_ts) && date(t.close_ts).length >= 4) set.add(date(t.close_ts).slice(0, 4));
    }
    return Array.from(set).sort((a, b) => b.localeCompare(a));
  }, [trades]);


  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const list = trades.filter((t) => {
      if (yearFilter !== "ALL" && !date(t.close_ts).startsWith(yearFilter)) return false;
      if (sideFilter !== "ALL" && t.side !== sideFilter) return false;
      if (outcomeFilter === "WIN" && t.win !== 1) return false;
      if (outcomeFilter === "LOSS" && t.win !== 0) return false;
      if (q) {
        const hay = `${t.title} ${t.ticker} ${t.event_id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });
    return [...list].sort((a, b) => {
      if (sortBy === "pnl_desc") return b.pnl - a.pnl;
      if (sortBy === "pnl_asc") return a.pnl - b.pnl;
      if (sortBy === "edge_desc") return edge(b) - edge(a);
      return b.close_ts - a.close_ts;
    });
  }, [trades, query, yearFilter, sideFilter, outcomeFilter, sortBy]);

  useEffect(() => {
    if (!selectedTrade) return;
    let cancelled = false;
    const frame = requestAnimationFrame(() => setLoadingCandles(true));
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
        cancelAnimationFrame(frame);
        if (!cancelled) setLoadingCandles(false);
      });
    return () => {
      cancelAnimationFrame(frame);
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
    const targetTs = selectedTrade.entry_ts;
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
  const stress = research.stress.filter(r => r.strategy === "M3" && r.horizon === horizon);
  const equityCurve = [
    { date: "Start", bankroll: capital, title: "Start" },
    ...trades.map(t => ({ date: date(t.label_ts).slice(2), bankroll: t.equity, title: t.title })),
  ];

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
                M3 simulated equity · {fmtUsd(capital, 0)} start · T−{horizon} · {primary.return_pct.toFixed(2)}% return
              </h1>
              <div className="mt-1.5 flex flex-wrap items-center gap-2.5 tabular-nums">
                <span className="text-[32px] font-semibold tracking-[-0.03em] text-[var(--ink)]">
                  {fmtUsd(primary.ending_equity, 2)}
                </span>
                <span
                  className="rounded-md px-2 py-0.5 text-[12px] font-semibold"
                  style={{ backgroundColor: "var(--lime)", color: "#0a1806" }}
                >
                  {fmtSignedUsd(primary.ending_equity - capital, 0)} (
                  {primary.avg_roi_pct == null ? "—" : primary.avg_roi_pct.toFixed(1) + "% mean trade ROI"}
                  )
                </span>
              </div>
            </div>

            <div className="flex gap-4 text-right text-[12px] tabular-nums">
              <div>
                <div className="text-[var(--ink-muted)]">Win rate</div>
                <div className="font-semibold text-[var(--ink)]">
                  {trades.length ? fmtPct(primary.wins / trades.length, 1) : "—"}
                </div>
              </div>
              <div>
                <div className="text-[var(--ink-muted)]">Max DD</div>
                <div className="font-semibold text-[var(--ink)]">
                  {primary.max_dd_pct.toFixed(2)}%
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
                <ReferenceLine y={capital} stroke="var(--border-strong)" strokeDasharray="3 4" />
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
                  type="stepAfter"
                  dataKey="bankroll"
                  stroke="var(--ink)"
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <div className="mt-5 border-t border-[var(--border)] pt-4 text-xs tabular-nums">
            <h2 className="text-sm font-semibold">M3 profit difference per eligible film</h2>
            <table className="my-2 w-full text-right">
              <thead className="text-[var(--ink-muted)]"><tr><th className="text-left">Control</th>
                <th>Mean</th><th>95% interval</th></tr></thead>
              <tbody>{research.comparisons.filter(c => !c.equal && c.horizon === horizon).map(c =>
                <tr key={c.control}>
                  <td className="py-1.5 text-left">{c.control}</td>
                  <td>{fmtSignedUsd(c.mean)}</td><td>{fmtSignedUsd(c.ci[0])} to {fmtSignedUsd(c.ci[1])}</td>
                </tr>)}</tbody>
            </table>
            <p className="text-[var(--ink-secondary)]">Films are grouped by closing week. An interval that includes zero leaves the advantage uncertain.</p>
          </div>
        </div>


        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 lg:col-span-5">
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-semibold">Strategy comparison</h2>
            <select aria-label="Comparison capital" value={compareCapital}
              className="rounded-lg bg-[var(--surface-subtle)] p-2 text-sm"
              onChange={e => setCompareCapital(Number(e.target.value))}>
              {Array.from(new Set(research.results.map(r => r.capital))).map(c =>
                <option key={c} value={c}>{fmtUsd(c, 0)} start</option>)}
            </select>
          </div>
          <table className="my-3 w-full text-right text-xs tabular-nums">
            <thead className="text-[var(--ink-muted)]"><tr>
              <th className="py-2 text-left">Days</th><th>Model</th><th>Wins / fills</th><th>Return</th><th>Max DD</th>
            </tr></thead>
            <tbody>{research.results.filter(r => r.capital === compareCapital).map(r =>
              <tr key={r.strategy + r.horizon}
                className={r.strategy === "M3" && r.horizon === horizon && compareCapital === capital
                  ? "bg-[var(--surface-subtle)] font-bold" : "border-t border-[var(--border)]"}>
                <td className="py-1.5 text-left">T−{r.horizon}</td><td>{r.strategy}</td>
                <td>{r.wins} / {r.n_trades}</td>
                <td className={r.return_pct < 0 ? "text-[var(--negative)]" : "text-[var(--positive)]"}>{r.return_pct.toFixed(2)}%</td>
                <td>{r.max_dd_pct.toFixed(2)}%</td>
              </tr>)}</tbody>
          </table>
          <p className="text-xs text-[var(--ink-secondary)]">NO · filtered NO &nbsp; M2 · market calibration &nbsp; M3 · full model</p>
        </div>
      </div>
      <div className="space-y-1 text-xs text-[var(--ink-secondary)]">
        <p>{research.assumption}</p>
        {stress.length > 0 && <details className="py-2">
          <summary className="cursor-pointer text-sm font-semibold text-[var(--ink)]">M3 returns by available contracts and slippage</summary>
          <table className="mt-3 w-full max-w-lg text-right tabular-nums">
            <thead><tr><th className="text-left">Contracts</th>
              {Array.from(new Set(stress.map(r => r.slip))).map(s => <th key={s}>{s}¢</th>)}</tr></thead>
            <tbody>{Array.from(new Set(stress.map(r => r.depth))).map(d =>
              <tr className="border-t border-[var(--border)]" key={d}><td className="py-2 text-left">{d}</td>
                {stress.filter(r => r.depth === d).map(r =>
                  <td key={r.slip}>{r.n_trades ? r.return_pct.toFixed(2)+"%" : "No fills"}</td>)}
              </tr>)}</tbody>
          </table>
        </details>}
        <p className="break-all">Phase 6 · {research.generated_at} · Run {research.run_id}</p>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[var(--border)] pb-3">
        <h2 className="font-semibold">M3 · T−{horizon} · {fmtUsd(capital, 0)} · {filtered.length} trades</h2>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--ink-muted)]" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                aria-label="Search films" placeholder="Search films"
                className="h-8 w-40 rounded-lg border border-[var(--border)] bg-[var(--surface)] pl-8 pr-2.5 text-[12px] text-[var(--ink)] placeholder:text-[var(--ink-muted)] "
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
              className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-2.5 text-[12px] font-medium text-[var(--ink)] "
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
                showMoreFilters || yearFilter !== "ALL" || sideFilter !== "ALL"
                  ? "border-[var(--ink)] bg-[var(--surface-subtle)] text-[var(--ink)]"
                  : "border-[var(--border)] bg-[var(--surface)] text-[var(--ink-secondary)]"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              <span>Filters</span>
            </button>
          </div>
      </div>

      {/* Collapsible Secondary Filters (Year and side) */}
      {showMoreFilters && (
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
            aria-label="Filter by side"
            value={sideFilter}
            onChange={(e) => setSideFilter(e.target.value as "ALL" | "YES" | "NO")}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] text-[var(--ink)]"
          >
            <option value="ALL">All sides</option>
            <option value="NO">NO only</option>
            <option value="YES">YES only</option>
          </select>
          {(yearFilter !== "ALL" || sideFilter !== "ALL") && (
            <button
              type="button"
              onClick={() => {
                setYearFilter("ALL");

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
                      {selectedTrade.side} {selectedTrade.side === "NO" ? "≤" : ">"}{selectedTrade.strike}%
                    </span>
                    <span className="text-[12px] font-medium text-[var(--ink-secondary)] tabular-nums">
                      {selectedTrade.win ? "Won" : "Lost"}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[12px] text-[var(--ink-muted)]">
                    {selectedTrade.ticker} · Entered {date(selectedTrade.entry_ts)} · Closed {date(selectedTrade.close_ts)}
                  </p>
                </div>

                <div className="flex flex-wrap gap-5 text-right tabular-nums">
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">
                      Entry (T-{horizon}d)
                    </div>
                    <div className="text-[15px] font-semibold text-[var(--ink)]">
                      {fmtCents(selectedTrade.price)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Buy Size</div>
                    <div className="text-[15px] font-semibold text-[var(--ink)]">
                      {fmtUsd(selectedTrade.stake, 0)}{" "}
                      <span className="text-[12px] font-normal text-[var(--ink-secondary)]">
                        ({selectedTrade.qty.toFixed(0)}x)
                      </span>
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">Edge</div>
                    <div className="text-[15px] font-semibold text-[var(--positive)]">
                      {fmtSignedCents(edge(selectedTrade))}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-[var(--ink-muted)]">PnL</div>
                    <div
                      className="text-[15px] font-semibold"
                      style={{
                        color:
                          selectedTrade.pnl >= 0
                            ? "var(--positive)"
                            : "var(--negative)",
                      }}
                    >
                      {fmtSignedUsd(selectedTrade.pnl)}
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
                          y={Number((selectedTrade.price * 100).toFixed(1))}
                          stroke="var(--ink)"
                          strokeDasharray="4 4"
                          label={{
                            value: `Entry ${fmtCents(selectedTrade.price)}`,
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
                            value: `T-${horizon}d`,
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
                  <th className="py-3 px-2">Model</th>
                  <th className="py-3 px-2">Fee / unit</th>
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
                        <button type="button" aria-pressed={isSelected}
                          className="text-left font-semibold text-[var(--ink)] hover:underline">{t.title}</button>
                        <div className="text-[11px] text-[var(--ink-muted)]">
                        {date(t.close_ts)} · {t.ticker}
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
                          {t.side} {t.side === "NO" ? "≤" : ">"}{t.strike}%
                        </span>
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--ink)]">
                        {fmtCents(t.price)}{" "}
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          (T-{horizon}d)
                        </span>
                      </td>
                      <td className="py-3 px-2 text-[var(--ink-secondary)]">
                        <span className="font-medium text-[var(--ink)]">
                          {fmtUsd(t.stake, 0)}
                        </span>{" "}
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          ({t.qty.toFixed(0)}x)
                        </span>
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--positive)]">
                        {fmtSignedCents(edge(t))}
                      </td>
                      <td className="py-3 px-2 text-[12px] text-[var(--ink-secondary)]">
                      {fmtPct(t.prob, 1)}
                      </td>
                      <td className="py-3 px-2 font-medium text-[var(--ink)]">
                      {fmtCents(t.fee)}
                      </td>
                      <td className="py-3 pl-2 pr-4 text-right">
                        <div
                          className="font-semibold"
                          style={{
                            color: t.pnl >= 0 ? "var(--positive)" : "var(--negative)",
                          }}
                        >
                          {fmtSignedUsd(t.pnl)}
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
    </section>
  );
}
