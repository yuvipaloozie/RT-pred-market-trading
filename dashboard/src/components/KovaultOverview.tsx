"use client";

import { useMemo, useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { ArrowUpRight, CheckCircle2 } from "lucide-react";
import type { PaperOrder, PortfolioSummary, UpcomingEvent } from "../lib/types";
import type { ActiveTab } from "./TopNav";
import { fmtCents, fmtPct, fmtSignedCents, fmtSignedUsd, fmtUsd } from "../lib/format";

interface KovaultOverviewProps {
  portfolio: PortfolioSummary;
  sleeves?: Record<string, PortfolioSummary>;
  upcomingEvents: UpcomingEvent[];
  paperOrders: PaperOrder[];
  isSettling: boolean;
  onCheckSettlements: () => void;
  onNavigate: (tab: ActiveTab) => void;
}

function SplitUsd({ value, size = "lg" }: { value: number; size?: "lg" | "md" }) {
  const formatted = fmtUsd(value, 2);
  const dotIdx = formatted.lastIndexOf(".");
  const whole = dotIdx >= 0 ? formatted.slice(0, dotIdx) : formatted;
  const cents = dotIdx >= 0 ? formatted.slice(dotIdx) : "";
  const textClass =
    size === "lg"
      ? "text-[34px] sm:text-[38px] font-semibold tracking-[-0.03em]"
      : "text-[24px] font-semibold tracking-[-0.025em]";

  return (
    <span className={`${textClass} tabular-nums leading-none`}>
      <span>{whole}</span>
      <span className="font-medium opacity-45">{cents}</span>
    </span>
  );
}

type SleeveId =
  | "S3_PURE_2STRIKE"
  | "S3_PURE_1STRIKE"
  | "PORT_A_FILTERED_NO"
  | "PORT_B_MARKET_CAL";

const SLEEVE_LABELS: Record<SleeveId, { short: string; tag: string }> = {
  S3_PURE_2STRIKE: { short: "S3-Pure 2-Strike (Primary)", tag: "2-STRIKE PURE" },
  S3_PURE_1STRIKE: { short: "S3-Pure 1-Strike (Shadow)", tag: "1-STRIKE SHADOW" },
  PORT_A_FILTERED_NO: { short: "Port A · Filtered NO", tag: "PORT A NO" },
  PORT_B_MARKET_CAL: { short: "Port B · M2 Market Cal", tag: "PORT B M2" },
};

export function KovaultOverview({
  portfolio,
  sleeves,
  upcomingEvents,
  paperOrders,
  isSettling,
  onCheckSettlements,
  onNavigate,
}: KovaultOverviewProps) {
  const [activeSleeve, setActiveSleeve] = useState<SleeveId>("S3_PURE_2STRIKE");
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const available = activeSleeve === "S3_PURE_2STRIKE" || Boolean(sleeves?.[activeSleeve]);
  const activePortfolio = available && sleeves?.[activeSleeve] || portfolio;
  const sleeveOrders = useMemo(
    () => paperOrders.filter((o) => (o.sleeve_id || "S3_PURE_2STRIKE") === activeSleeve),
    [paperOrders, activeSleeve]
  );

  const paperSeries = useMemo(() => {
    const start = activePortfolio.initial_bankroll || 1000;
    const pts = [{ label: "Start", title: "Initial paper bankroll", value: start, pnl: 0 }];
    const settled = [...sleeveOrders]
      .filter((o) => o.status === "SETTLED_WIN" || o.status === "SETTLED_LOSS")
      .sort((a, b) => (a.settled_at || a.created_at).localeCompare(b.settled_at || b.created_at));
    let running = start;
    for (const o of settled) {
      running = Number((running + (o.pnl_taker_usd ?? 0)).toFixed(2));
      pts.push({
        label: (o.settled_at || o.created_at).slice(5, 10),
        title: `${o.movie_title} (${o.side} ${o.side === "NO" ? "≤" : ">"}${o.strike}%)`,
        value: running,
        pnl: o.pnl_taker_usd ?? 0,
      });
    }
    if (pts.length === 1) {
      pts.push({
        label: "Live",
        title: `${activePortfolio.open_orders} open paper position${activePortfolio.open_orders === 1 ? "" : "s"}`,
        value: activePortfolio.current_bankroll_taker,
        pnl: activePortfolio.realized_pnl_taker,
      });
    }
    return pts;
  }, [sleeveOrders, activePortfolio]);

  const baseline = activePortfolio.initial_bankroll || 1000;
  const activePt =
    hoveredIdx !== null && paperSeries[hoveredIdx]
      ? paperSeries[hoveredIdx]
      : paperSeries[paperSeries.length - 1];

  const deltaUsd = activePt.value - baseline;
  const deltaPct = baseline > 0 ? deltaUsd / baseline : 0;

  // Strictly Live Paper metrics
  const riskRatio =
    activePortfolio.current_bankroll_taker > 0
      ? Math.min(1, activePortfolio.open_risk_usd / activePortfolio.current_bankroll_taker)
      : 0;
  const litRiskDots = Math.round(riskRatio * 50);

  const liveEligible = upcomingEvents.filter((e) => e.best_signal !== null);
  const preEmbargoCount = upcomingEvents.filter(
    (e) => e.embargo_status === "PRE_EMBARGO_WINDOW"
  ).length;
  const avgLiveEdge =
    liveEligible.length > 0
      ? liveEligible.reduce((s, e) => s + (e.best_signal?.taker_edge || 0), 0) /
        liveEligible.length
      : 0;
  const litSignalBars = Math.round(
    (liveEligible.length / Math.max(1, upcomingEvents.length)) * 20
  );

  // Strictly live signal mix from upcomingEvents (proportional diameters)
  const noCount = upcomingEvents.filter((e) => e.best_signal?.best_side === "NO").length;
  const yesCount = upcomingEvents.filter((e) => e.best_signal?.best_side === "YES").length;
  const watchCount = upcomingEvents.length - noCount - yesCount;
  const totalLive = Math.max(1, upcomingEvents.length);
  const bubbles = [
    {
      key: "no",
      label: "NO Edge",
      count: noCount,
      pct: Math.round((noCount / totalLive) * 100),
      bg: "#0d0f12",
      fg: "#ffffff",
      darkBg: "#252b35",
    },
    {
      key: "watch",
      label: "Watch",
      count: watchCount,
      pct: Math.round((watchCount / totalLive) * 100),
      bg: "var(--lime)",
      fg: "#0a1806",
      darkBg: "var(--lime)",
    },
    {
      key: "yes",
      label: "YES Edge",
      count: yesCount,
      pct: Math.round((yesCount / totalLive) * 100),
      bg: "var(--mist)",
      fg: "#0d0f12",
      darkBg: "var(--mist)",
    },
  ].sort((a, b) => b.count - a.count);

  const diameterFor = (pct: number) => Math.round(52 + (pct / 100) * 56);

  if (!available) return <button onClick={() => setActiveSleeve("S3_PURE_2STRIKE")}>
    Selected sleeve unavailable. Return to primary.
  </button>;

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
      {/* LEFT COLUMN (6 cols): Live Paper Equity + 3 Live Micro-Viz Tiles */}
      <div className="flex flex-col gap-6 lg:col-span-6">
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-6">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <div>
              <h1 className="text-[14px] font-medium text-[var(--ink-secondary)]">
                Live paper equity ({fmtUsd(baseline, 0)} account)
              </h1>
              <div className="mt-2 flex flex-wrap items-center gap-2.5 text-[var(--ink)]">
                <SplitUsd value={activePt.value} size="lg" />
                <span
                  className="rounded-md px-2.5 py-1 text-[12px] font-semibold tabular-nums"
                  style={{
                    backgroundColor:
                      deltaUsd > 0
                        ? "var(--lime)"
                        : deltaUsd < 0
                          ? "var(--negative-bg)"
                          : "var(--surface-subtle)",
                    color:
                      deltaUsd > 0
                        ? "#0a1806"
                        : deltaUsd < 0
                          ? "var(--negative)"
                          : "var(--ink-secondary)",
                  }}
                >
                  {fmtSignedUsd(deltaUsd)} ({deltaUsd >= 0 ? "+" : ""}
                  {fmtPct(deltaPct, 1)})
                </span>
              </div>
              <p className="mt-1.5 text-[12px] text-[var(--ink-muted)]">
                {activePt.title}
              </p>
            </div>

            <button
              type="button"
              onClick={() => onNavigate("history")}
              className="inline-flex h-8 items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-3 text-[12px] font-medium text-[var(--ink)] hover:bg-[var(--surface-hover)]"
            >
              <span>OOS Backtest</span>
              <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div
            className="mt-5 h-[220px] w-full"
            onMouseLeave={() => setHoveredIdx(null)}
          >
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                data={paperSeries}
                margin={{ top: 10, right: 8, left: -12, bottom: 0 }}
                onMouseMove={(state) => {
                  const idx = state?.activeTooltipIndex;
                  if (typeof idx === "number") setHoveredIdx(idx);
                }}
              >
                <CartesianGrid
                  stroke="var(--chart-grid)"
                  strokeDasharray="2 3"
                  vertical={false}
                />
                <XAxis
                  dataKey="label"
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                />
                <YAxis
                  orientation="right"
                  domain={["auto", "auto"]}
                  tickFormatter={(v) => `$${Number(v).toFixed(0)}`}
                  tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
                  tickLine={false}
                  axisLine={false}
                  width={48}
                />
                <ReferenceLine
                  y={baseline}
                  stroke="var(--border-strong)"
                  strokeDasharray="3 4"
                />
                <Tooltip
                  content={() => null}
                  cursor={{ stroke: "var(--border-strong)", strokeWidth: 1 }}
                />
                <Line
                  type="monotone"
                  dataKey="value"
                  stroke="var(--ink)"
                  strokeWidth={2}
                  dot={{ r: 3.5, fill: "var(--ink)", stroke: "var(--lime)", strokeWidth: 2 }}
                  activeDot={{
                    r: 5,
                    fill: "var(--ink)",
                    stroke: "var(--lime)",
                    strokeWidth: 3,
                  }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Bottom-Left: 3 Strictly Live Paper Micro-Viz Tiles */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[13px] font-medium text-[var(--ink-secondary)]">
              S3 Eligible Films
            </div>
            <div className="mt-2 flex items-baseline gap-1.5 tabular-nums">
              <span className="text-[22px] font-semibold tracking-[-0.02em] text-[var(--ink)]">
                {liveEligible.length}
              </span>
              <span className="text-[13px] text-[var(--ink-muted)]">
                / {upcomingEvents.length} live
              </span>
            </div>
            <div className="mt-4 flex h-11 items-end gap-[3px]" aria-hidden="true">
              {Array.from({ length: 20 }).map((_, i) => (
                <span
                  key={i}
                  className="flex-1 rounded-sm"
                  style={{
                    height: i < litSignalBars ? "100%" : "40%",
                    backgroundColor:
                      i < litSignalBars ? "var(--lime)" : "var(--surface-subtle)",
                  }}
                />
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[13px] font-medium text-[var(--ink-secondary)]">
              Capital Deployed
            </div>
            <div className="mt-2 flex items-baseline gap-1.5 tabular-nums">
              <span className="text-[22px] font-semibold tracking-[-0.02em] text-[var(--ink)]">
                {Math.round(riskRatio * 100)}%
              </span>
              <span className="text-[12px] text-[var(--ink-muted)]">
                of {fmtUsd(activePortfolio.current_bankroll_taker, 0)}
              </span>
            </div>
            <div className="mt-4 grid grid-cols-10 gap-1">
              {Array.from({ length: 50 }).map((_, i) => (
                <span
                  key={i}
                  className="h-2 w-2 rounded-full"
                  style={{
                    backgroundColor:
                      i < litRiskDots ? "var(--lime)" : "var(--surface-subtle)",
                  }}
                />
              ))}
            </div>
          </div>

          <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-4">
            <div className="text-[13px] font-medium text-[var(--ink-secondary)]">
              Avg. Live Edge
            </div>
            <div className="mt-2 text-[22px] font-semibold tracking-[-0.02em] text-[var(--positive)] tabular-nums">
              {fmtSignedCents(avgLiveEdge)}
            </div>
            <div className="mt-4 space-y-1 text-[12px] text-[var(--ink-secondary)] tabular-nums">
              <div className="flex justify-between">
                <span>T-14 to T-5</span>
                <span className="font-semibold text-[var(--ink)]">{preEmbargoCount} films</span>
              </div>
              <div className="flex justify-between">
                <span>Sizing</span>
                <span className="font-semibold text-[var(--ink)]">
                  {activePortfolio.sizing_method === "flat" ? "Flat" : activePortfolio.kelly_mult + "× Kelly"} · {fmtPct(activePortfolio.max_movie_risk_pct, 0)} cap
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* RIGHT COLUMN (6 cols): 3 Strictly Live Paper Cards + Proportional Signal Mix + Live Orders */}
      <div className="flex flex-col gap-6 lg:col-span-6">
        <section className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <h2 className="text-[15px] font-semibold text-[var(--ink)]">
                Paper Account
              </h2>
              <select
                aria-label="Select paper sleeve"
                value={activeSleeve}
                onChange={(e) => {
                  setActiveSleeve(e.target.value as SleeveId);
                  setHoveredIdx(null);
                }}
                className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-2.5 text-[12px] font-medium text-[var(--ink)] "
              >
                {(Object.keys(SLEEVE_LABELS) as SleeveId[]).map((sid) => (
                  <option disabled={sid !== "S3_PURE_2STRIKE" && !sleeves?.[sid]} key={sid} value={sid}>
                    {SLEEVE_LABELS[sid].short}
                  </option>
                ))}
              </select>
            </div>
            <button
              type="button"
              onClick={onCheckSettlements}
              disabled={isSettling}
              className="inline-flex h-8 items-center gap-1.5 rounded-lg border border-[var(--border)] bg-[var(--surface-subtle)] px-3 text-[12px] font-medium text-[var(--ink)] hover:bg-[var(--surface-hover)] disabled:opacity-60"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>{isSettling ? "Checking..." : "Settle"}</span>
            </button>
          </div>

          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
            {/* Card 1: Lime — Paper Bankroll */}
            <div
              className="flex flex-col justify-between rounded-xl p-4 text-[#0d0f12]"
              style={{
                background: "linear-gradient(135deg, #96ed6b 0%, #aef584 100%)",
              }}
            >
              <div className="flex items-center justify-between text-[11px] font-semibold opacity-80">
                <span>Paper Bankroll</span>
                <span>{SLEEVE_LABELS[activeSleeve].tag}</span>
              </div>
              <div className="my-4">
                <SplitUsd value={activePortfolio.current_bankroll_taker} size="md" />
              </div>
              <div className="flex items-center justify-between text-[11px] font-medium opacity-80 tabular-nums">
                <span>0.15x Kelly</span>
                <span>3% / film</span>
              </div>
            </div>

            {/* Card 2: Mint — Realized PnL */}
            <div
              className="flex flex-col justify-between rounded-xl p-4 text-[#0d0f12]"
              style={{
                background: "linear-gradient(135deg, #87f0bc 0%, #a5f5ce 100%)",
              }}
            >
              <div className="flex items-center justify-between text-[11px] font-semibold opacity-80">
                <span>Realized PnL</span>
                <span>{activePortfolio.settled_orders} SETTLED</span>
              </div>
              <div className="my-4">
                <SplitUsd value={activePortfolio.realized_pnl_taker} size="md" />
              </div>
              <div className="flex items-center justify-between text-[11px] font-medium opacity-80 tabular-nums">
                <span>Taker fills only</span>
                <span>Net fee</span>
              </div>
            </div>

            {/* Card 3: Silver Mist — Open Exposure */}
            <div
              className="flex flex-col justify-between rounded-xl p-4 text-[#0d0f12]"
              style={{
                background: "linear-gradient(135deg, #dde7ec 0%, #edf2f5 100%)",
              }}
            >
              <div className="flex items-center justify-between text-[11px] font-semibold opacity-75">
                <span>Open Exposure</span>
                <span>{activePortfolio.open_orders} OPEN</span>
              </div>
              <div className="my-4">
                <SplitUsd value={activePortfolio.open_risk_usd} size="md" />
              </div>
              <div className="flex items-center justify-between text-[11px] font-medium opacity-75 tabular-nums">
                <span>35–92¢ filter</span>
                <span>Edge &ge; 3¢</span>
              </div>
            </div>
          </div>
        </section>

        {/* Bottom-Right: Proportional Live Signal Mix + Live Paper Orders Feed */}
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-12">
          <section className="flex flex-col justify-between rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:col-span-5">
            <div className="flex items-center justify-between">
              <h2 className="text-[14px] font-semibold text-[var(--ink)]">
                Live signal mix
              </h2>
              <button
                type="button"
                onClick={() => onNavigate("scanner")}
                aria-label="Open live scanner"
                className="text-[var(--ink-muted)] hover:text-[var(--ink)]"
              >
                <ArrowUpRight className="h-4 w-4" />
              </button>
            </div>

            <div className="my-4 flex flex-wrap items-center justify-center gap-2">
              {bubbles.map((b) => {
                const d = diameterFor(b.pct);
                return (
                  <div
                    key={b.key}
                    style={{
                      width: `${d}px`,
                      height: `${d}px`,
                      backgroundColor: b.bg,
                      color: b.fg,
                    }}
                    className="flex flex-col items-center justify-center rounded-full text-center"
                  >
                    <span className="text-[15px] font-semibold leading-tight tabular-nums">
                      {b.pct}%
                    </span>
                    <span className="text-[10px] font-medium opacity-85">{b.label}</span>
                  </div>
                );
              })}
            </div>

            <div className="flex items-baseline justify-between border-t border-[var(--border)] pt-3 text-[12px]">
              <span className="text-[var(--ink-muted)]">Upcoming films</span>
              <span className="text-[16px] font-semibold text-[var(--ink)] tabular-nums">
                {upcomingEvents.length}
              </span>
            </div>
          </section>

          <section className="flex flex-col justify-between rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-5 sm:col-span-7">
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-[14px] font-semibold text-[var(--ink)]">
                Paper orders
              </h2>
              <button
                type="button"
                onClick={() => onNavigate("ledger")}
                className="rounded-lg border border-[var(--border)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink)] hover:bg-[var(--surface-subtle)]"
              >
                View All ({sleeveOrders.length})
              </button>
            </div>

            <div className="mt-3 divide-y divide-[var(--border)]">
              {sleeveOrders.slice(0, 6).map((o) => {
                const isWin = o.status === "SETTLED_WIN";
                const isLoss = o.status === "SETTLED_LOSS";
                return (
                  <div
                    key={o.order_id}
                    className="flex items-center justify-between gap-3 py-2.5"
                  >
                    <div className="flex min-w-0 items-center gap-2.5">
                      <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-[var(--surface-subtle)] text-[11px] font-semibold text-[var(--ink)]">
                        {o.movie_title.slice(0, 2).toUpperCase()}
                      </span>
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          <span className="truncate text-[13px] font-semibold text-[var(--ink)]">
                            {o.movie_title}
                          </span>
                          {isWin ? (
                            <span
                              className="shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold"
                              style={{ backgroundColor: "var(--lime)", color: "#0a1806" }}
                            >
                              Won
                            </span>
                          ) : isLoss ? (
                            <span className="shrink-0 rounded bg-[var(--negative-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--negative)]">
                              Lost
                            </span>
                          ) : (
                            <span className="shrink-0 rounded border border-[var(--border-strong)] px-1.5 py-0.5 text-[10px] font-medium text-[var(--ink-secondary)]">
                              Open
                            </span>
                          )}
                        </div>
                        <div className="truncate text-[11px] text-[var(--ink-muted)] tabular-nums">
                          {o.side} {o.side === "NO" ? "≤" : ">"}{o.strike}% · Taker {fmtCents(o.taker_price)}
                        </div>
                      </div>
                    </div>
                    <div className="shrink-0 text-right tabular-nums">
                      <div className="text-[13px] font-semibold text-[var(--ink)]">
                        {fmtUsd(o.stake_usd)}
                      </div>
                      <div className="text-[11px] font-medium text-[var(--positive)]">
                        {fmtSignedCents(o.taker_edge)}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
