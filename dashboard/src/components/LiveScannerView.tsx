"use client";

import { useMemo, useState } from "react";
import { ChevronDown, ChevronRight, ExternalLink, Film, PlayCircle } from "lucide-react";
import type { UpcomingEvent } from "../lib/types";
import { SurvivalCurveChart } from "./SurvivalCurveChart";
import {
  embargoLabel,
  fmtCents,
  fmtCompact,
  fmtPct,
  fmtSignedCents,
  fmtUsd,
  rejectLabel,
} from "../lib/format";

interface LiveScannerViewProps {
  events: UpcomingEvent[];
}

type WindowFilter = "all" | "active_pure" | "watchlist" | "blocked";

export function LiveScannerView({ events }: LiveScannerViewProps) {
  const [filter, setFilter] = useState<WindowFilter>("all");
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [showSubModels, setShowSubModels] = useState(false);

  const isBlockedStatus = (s: string) =>
    s === "POST_EMBARGO" ||
    s === "POST_EMBARGO_RT_LIVE" ||
    s === "RT_UNVERIFIED" ||
    s === "FESTIVAL_REGIME_B";

  const filtered = useMemo(() => {
    return events.filter((e) => {
      if (filter === "active_pure") return e.embargo_status === "PRE_EMBARGO_WINDOW";
      if (filter === "watchlist") return e.embargo_status === "TOO_EARLY";
      if (filter === "blocked") return isBlockedStatus(e.embargo_status);
      return true;
    });
  }, [events, filter]);

  const counts = useMemo(
    () => ({
      all: events.length,
      active_pure: events.filter((e) => e.embargo_status === "PRE_EMBARGO_WINDOW").length,
      watchlist: events.filter((e) => e.embargo_status === "TOO_EARLY").length,
      blocked: events.filter((e) => isBlockedStatus(e.embargo_status)).length,
    }),
    [events]
  );

  const filterButtons: { id: WindowFilter; label: string; count: number }[] = [
    { id: "all", label: "All", count: counts.all },
    { id: "active_pure", label: "Before reviews", count: counts.active_pure },
    { id: "watchlist", label: "Watchlist (>14d)", count: counts.watchlist },
    { id: "blocked", label: "Blocked", count: counts.blocked },
  ];

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-[18px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
          Live Kalshi scanner
        </h2>

        <div className="inline-flex flex-wrap items-center gap-1 rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5">
          {filterButtons.map((fb) => {
            const active = filter === fb.id;
            return (
              <button
                key={fb.id}
                type="button"
                aria-pressed={active}
                onClick={() => setFilter(fb.id)}
                className={`rounded-md px-3 py-1 text-[12px] font-medium transition-colors ${
                  active
                    ? "bg-[#0d0f12] text-white dark:bg-white dark:text-[#0d0f12]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink)]"
                }`}
              >
                {fb.label} <span className="ml-1 opacity-70 tabular-nums">{fb.count}</span>
              </button>
            );
          })}
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-10 text-center">
          <Film className="mx-auto h-6 w-6 text-[var(--ink-muted)]" />
          <p className="mt-2 text-[14px] font-medium text-[var(--ink)]">
            No live markets match this window
          </p>
        </div>
      ) : (
        <div className="divide-y divide-[var(--border)] overflow-hidden rounded-2xl border border-[var(--border)] bg-[var(--surface)]">
          {filtered.map((ev) => {
            const isExpanded = expandedId === ev.event_ticker;
            const emb = embargoLabel(ev.embargo_status);
            const sig = ev.best_signal;
            const mkt = ev.mkt_implied_mean ?? 50;
            const mod = ev.p_ens_mean ?? 50;
            const diff = ev.model_vs_mkt_pts;

            const embToneClass =
              emb.tone === "positive"
                ? "bg-[var(--positive-bg)] text-[var(--positive)]"
                : emb.tone === "warning"
                  ? "bg-[var(--warning-bg)] text-[var(--warning)]"
                  : emb.tone === "negative"
                    ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                    : "bg-[var(--surface-subtle)] text-[var(--ink-secondary)]";

            return (
              <div key={ev.event_ticker}>
                <div
                  role="button"
                  aria-expanded={isExpanded}
                  tabIndex={0}
                  onClick={() =>
                    setExpandedId(isExpanded ? null : ev.event_ticker)
                  }
                  onKeyDown={(e) => {
                    if (e.key === "Enter" || e.key === " ") {
                      e.preventDefault();
                      setExpandedId(isExpanded ? null : ev.event_ticker);
                    }
                  }}
                  className="flex w-full cursor-pointer flex-col gap-3 px-4 py-3.5 text-left transition-colors hover:bg-[var(--surface-subtle)] sm:px-5 lg:flex-row lg:items-center lg:justify-between"
                >
                  {/* Movie title & embargo timing */}
                  <div className="flex min-w-0 items-start gap-3 lg:w-[32%]" title={ev.event_ticker}>
                    <span className="mt-0.5 text-[var(--ink-muted)]">
                      {isExpanded ? (
                        <ChevronDown className="h-4 w-4" />
                      ) : (
                        <ChevronRight className="h-4 w-4" />
                      )}
                    </span>
                    <div className="min-w-0">
                      <div className="truncate text-[15px] font-semibold text-[var(--ink)]">
                        {ev.movie_title}
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[12px] text-[var(--ink-secondary)]">
                        <span className="tabular-nums">
                          {ev.release_date || "TBD"}
                          {ev.days_to_close !== null ? ` (${ev.days_to_close.toFixed(0)}d)` : ""}
                        </span>
                        <span className={`rounded px-1.5 py-0.5 text-[11px] font-medium ${embToneClass}`}>
                          {emb.text}
                        </span>
                        <span
                          title={
                            (ev.critic_review_count || 0) > 0
                              ? `Live Rotten Tomatoes critic reviews detected (${ev.critic_review_count}) — Regime A blocked`
                              : "0 live Rotten Tomatoes critic reviews detected"
                          }
                          className={`rounded px-1.5 py-0.5 text-[10px] font-semibold tabular-nums ${
                            (ev.critic_review_count || 0) > 0
                              ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                              : "bg-[var(--surface-subtle)] text-[var(--ink-secondary)]"
                          }`}
                        >
                          {ev.critic_review_count || 0} reviews
                          {ev.rt_score_live !== null && ev.rt_score_live !== undefined
                            ? ` · ${ev.rt_score_live}%`
                            : ""}
                        </span>
                        {ev.mkt_implied_mean !== null && (
                          <span
                            title={
                              ev.mkt_implied_mean < 75
                                ? "Lower implied score group"
                                : "Higher implied score group"
                            }
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              ev.mkt_implied_mean < 75
                                ? "bg-[var(--positive-bg)] text-[var(--positive)]"
                                : "bg-[var(--warning-bg)] text-[var(--warning)]"
                            }`}
                          >
                            {ev.mkt_implied_mean < 75 ? "<75% zone" : ">=75% prestige"}
                          </span>
                        )}
                        {diff !== null && Math.abs(diff) > 15 && (
                          <span
                            title="Forecast differs from market by more than 15 points"
                            className="rounded bg-[var(--warning-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--warning)]"
                          >
                            &gt;15pt gap
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Model vs Market Implied Score Gauge */}
                  <div className="lg:w-[26%]">
                    <div className="flex items-center justify-between text-[12px] tabular-nums">
                      <span className="text-[var(--ink-secondary)]">
                        Mkt <strong className="font-semibold text-[var(--ink)]">{mkt.toFixed(1)}%</strong>
                      </span>
                      <span className="text-[var(--ink-secondary)]">
                        Base <strong className="font-semibold text-[var(--ink)]">{mod.toFixed(1)}%</strong>
                      </span>
                      {diff !== null && (
                        <span
                          className="font-medium"
                          style={{
                            color: diff < 0 ? "var(--negative)" : "var(--positive)",
                          }}
                        >
                          {diff > 0 ? "+" : ""}
                          {diff.toFixed(1)}
                        </span>
                      )}
                    </div>
                    <div className="relative mt-1.5 h-2 w-full rounded-full border border-[var(--border)] bg-[var(--surface-subtle)]">
                      <div
                        className="absolute top-1/2 h-3 w-1 -translate-y-1/2 rounded-full bg-[var(--ink)]"
                        style={{ left: `${Math.min(98, Math.max(2, mkt))}%` }}
                      />
                      <div
                        className="absolute top-1/2 h-2.5 w-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-[var(--surface)] bg-[var(--lime)]"
                        style={{ left: `${Math.min(98, Math.max(2, mod))}%` }}
                      />
                    </div>
                  </div>

                  {/* YouTube PIT Trailer (inline link, no duplicate banner) */}
                  <div className="lg:w-[18%]">
                    {ev.youtube && ev.youtube.views ? (
                      <div className="flex items-center gap-1.5 text-[12px] text-[var(--ink-secondary)] tabular-nums">
                        <PlayCircle className="h-3.5 w-3.5 shrink-0 text-[var(--ink-muted)]" />
                        <span className="font-medium text-[var(--ink)]">
                          {fmtCompact(ev.youtube.views)}
                        </span>
                        {ev.youtube.trailer_lead_days !== null && (
                          <span className="text-[var(--ink-muted)]">
                            · {ev.youtube.trailer_lead_days}d
                          </span>
                        )}
                        {ev.youtube.video_id && (
                          <a
                            href={`https://www.youtube.com/watch?v=${ev.youtube.video_id}`}
                            target="_blank"
                            rel="noreferrer"
                            onClick={(e) => e.stopPropagation()}
                            title={ev.youtube.video_title || "Watch trailer"}
                            className="ml-0.5 text-[var(--ink-muted)] hover:text-[var(--ink)]"
                          >
                            <ExternalLink className="h-3 w-3" />
                          </a>
                        )}
                      </div>
                    ) : (
                      <span className="text-[12px] text-[var(--ink-muted)]">No trailer</span>
                    )}
                    <div className="mt-0.5 text-[11px] text-[var(--ink-muted)] tabular-nums">
                      {ev.n_strikes} strikes · {fmtCompact(ev.total_volume)} vol
                    </div>
                  </div>

                  {/* Best S3 Signal */}
                  <div className="flex items-center justify-between gap-3 lg:w-[24%] lg:justify-end">
                    {sig ? (
                      <div className="text-right tabular-nums">
                        <div className="flex items-center justify-end gap-1.5">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                              sig.best_side === "NO"
                                ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                                : "bg-[var(--positive-bg)] text-[var(--positive)]"
                            }`}
                          >
                            {sig.best_side} {sig.best_side === "NO" ? "≤" : ">"}{sig.strike}%
                          </span>
                          <span className="text-[13px] font-semibold text-[var(--positive)]">
                            {fmtSignedCents(sig.taker_edge)}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[12px] text-[var(--ink-secondary)]">
                          {fmtCents(sig.taker_cost)} · {fmtUsd(sig.kelly_stake_usd)}
                        </div>
                      </div>
                    ) : (
                      <span className="rounded-md border border-[var(--border)] px-2.5 py-1 text-[12px] text-[var(--ink-muted)]">
                        No S3 edge
                      </span>
                    )}
                  </div>
                </div>

                {/* Inline Expanded Survival Curve + Streamlined Strike Ladder */}
                {isExpanded && (
                  <div className="border-t border-[var(--border)] bg-[var(--surface-subtle)] px-4 py-4 sm:px-5">
                    <SurvivalCurveChart
                      strikes={ev.strikes}
                      bestTicker={sig?.ticker || null}
                      mktImpliedMean={ev.mkt_implied_mean}
                      ensMean={ev.p_ens_mean}
                    />

                    <div className="mb-2 flex items-center justify-between">
                      <span className="text-[12px] font-medium text-[var(--ink-secondary)]">
                        Strike ladder ({ev.strikes.length})
                      </span>
                      <button
                        type="button"
                        onClick={() => setShowSubModels((v) => !v)}
                        className="rounded-md border border-[var(--border)] bg-[var(--surface)] px-2.5 py-1 text-[11px] font-medium text-[var(--ink-secondary)] hover:text-[var(--ink)]"
                      >
                        {showSubModels ? "Hide sub-models" : "Show sub-models"}
                      </button>
                    </div>

                    <div className="overflow-x-auto rounded-xl border border-[var(--border)] bg-[var(--surface)]">
                      <table className="w-full min-w-[680px] text-left text-[12px]">
                        <thead>
                          <tr className="border-b border-[var(--border)] text-[11px] font-medium text-[var(--ink-muted)]">
                            <th className="py-2.5 pl-3 pr-2">Strike</th>
                            <th className="py-2.5 px-2">YES Bid / Ask</th>
                            <th className="py-2.5 px-2">Depth</th>
                            {showSubModels && <th className="py-2.5 px-2">CatBoost</th>}
                            {showSubModels && <th className="py-2.5 px-2">Ridge</th>}
                            <th className="py-2.5 px-2">Model YES</th>
                            <th className="py-2.5 px-2">Side</th>
                            <th className="py-2.5 px-2">Taker (Edge)</th>
                            <th className="py-2.5 px-2">Maker estimate (edge)</th>
                            <th className="py-2.5 pl-2 pr-3 text-right">Stake / Filter</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-[var(--border)] tabular-nums">
                          {ev.strikes.map((s) => {
                            const isBest = sig?.ticker === s.ticker;
                            return (
                              <tr
                                key={s.ticker}
                                title={s.ticker}
                                style={
                                  isBest
                                    ? { backgroundColor: "var(--positive-bg)" }
                                    : undefined
                                }
                                className="hover:bg-[var(--surface-subtle)]"
                              >
                                <td className="py-2.5 pl-3 pr-2 font-semibold text-[var(--ink)]">
                                  &gt;{s.strike}%
                                </td>
                                <td className="py-2.5 px-2 text-[var(--ink)]">
                                  {fmtCents(s.yes_bid, 0)} / {fmtCents(s.yes_ask, 0)}
                                  {s.spread > 0.06 && (
                                    <span
                                      title="Spread > 6c exceeds Phase 3 governance limit"
                                      className="ml-1.5 rounded bg-[var(--warning-bg)] px-1 py-0.5 text-[10px] font-semibold text-[var(--warning)]"
                                    >
                                      {fmtCents(s.spread, 0)} wide
                                    </span>
                                  )}
                                </td>
                                <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                                  {fmtCompact(s.yes_bid_depth)} / {fmtCompact(s.yes_ask_depth)}
                                </td>
                                {showSubModels && (
                                  <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                                    {fmtPct(s.p_catboost, 1)}
                                  </td>
                                )}
                                {showSubModels && (
                                  <td className="py-2.5 px-2 text-[var(--ink-secondary)]">
                                    {fmtPct(s.p_ridge, 1)}
                                  </td>
                                )}
                                <td className="py-2.5 px-2 font-medium text-[var(--ink)]">
                                  {fmtPct(s.p_regime_a, 1)}
                                </td>
                                <td className="py-2.5 px-2">
                                  <span
                                    className={`rounded px-1.5 py-0.5 text-[11px] font-semibold ${
                                      s.best_side === "NO"
                                        ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                                        : "bg-[var(--positive-bg)] text-[var(--positive)]"
                                    }`}
                                  >
                                    {s.best_side}
                                  </span>
                                </td>
                                <td className="py-2.5 px-2">
                                  <span className="text-[var(--ink)]">{fmtCents(s.taker_cost)}</span>{" "}
                                  <span
                                    style={{
                                      color:
                                        s.taker_edge >= 0.03
                                          ? "var(--positive)"
                                          : "var(--ink-muted)",
                                    }}
                                  >
                                    ({fmtSignedCents(s.taker_edge)})
                                  </span>
                                </td>
                                <td className="py-2.5 px-2">
                                  <span className="text-[var(--ink)]">{fmtCents(s.maker_cost)}</span>{" "}
                                  <span
                                    style={{
                                      color:
                                        s.maker_edge >= 0.03
                                          ? "var(--positive)"
                                          : "var(--ink-muted)",
                                    }}
                                  >
                                    ({fmtSignedCents(s.maker_edge)})
                                  </span>
                                </td>
                                <td className="py-2.5 pl-2 pr-3 text-right">
                                  {s.s3_eligible ? (
                                    <span className="font-semibold text-[var(--positive)]">
                                      {fmtUsd(s.kelly_stake_usd)}
                                      {isBest ? " · Best" : ""}
                                    </span>
                                  ) : (
                                    <span className="text-[var(--ink-muted)]">
                                      {rejectLabel(s.reject_reason)}
                                    </span>
                                  )}
                                </td>
                              </tr>
                            );
                          })}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </section>
  );
}
