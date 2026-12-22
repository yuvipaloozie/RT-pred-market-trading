"use client";

import { Fragment, useMemo, useState } from "react";
import { ChevronDown, ChevronRight, ClipboardList } from "lucide-react";
import type { PaperOrder, UpcomingEvent } from "../lib/types";
import {
  embargoLabel,
  fmtCents,
  fmtPct,
  fmtSignedCents,
  fmtSignedUsd,
  fmtUsd,
  rejectLabel,
} from "../lib/format";

interface PaperLedgerViewProps {
  orders: PaperOrder[];
  upcomingEvents: UpcomingEvent[];
}

type LedgerSleeveId =
  | "S3_PURE_2STRIKE"
  | "S3_PURE_1STRIKE"
  | "PORT_A_FILTERED_NO"
  | "PORT_B_MARKET_CAL";

export function PaperLedgerView({ orders, upcomingEvents }: PaperLedgerViewProps) {
  const [sleeveFilter, setSleeveFilter] = useState<LedgerSleeveId>("S3_PURE_2STRIKE");
  const [statusFilter, setStatusFilter] = useState<"all" | "open" | "won" | "lost">("all");
  const [sortBy, setSortBy] = useState<"newest" | "edge" | "close">("newest");
  const [expandedOrderId, setExpandedOrderId] = useState<string | null>(null);

  const eventByTicker = useMemo(() => {
    const map = new Map<string, UpcomingEvent>();
    for (const ev of upcomingEvents) {
      map.set(ev.event_ticker, ev);
    }
    return map;
  }, [upcomingEvents]);

  const sleeveOrders = useMemo(
    () => orders.filter((o) => (o.sleeve_id || "S3_PURE_2STRIKE") === sleeveFilter),
    [orders, sleeveFilter]
  );

  const heldTickersByEvent = useMemo(() => {
    const map = new Map<string, Set<string>>();
    for (const o of sleeveOrders) {
      if (!map.has(o.event_ticker)) map.set(o.event_ticker, new Set());
      map.get(o.event_ticker)!.add(o.ticker);
    }
    return map;
  }, [sleeveOrders]);

  const filtered = useMemo(() => {
    const list = sleeveOrders.filter((o) => {
      if (statusFilter === "open" && o.status !== "OPEN") return false;
      if (statusFilter === "won" && o.status !== "SETTLED_WIN") return false;
      if (statusFilter === "lost" && o.status !== "SETTLED_LOSS") return false;
      return true;
    });
    return [...list].sort((a, b) => {
      if (sortBy === "edge") return b.taker_edge - a.taker_edge;
      if (sortBy === "close") return (a.days_to_close ?? 999) - (b.days_to_close ?? 999);
      return b.created_at.localeCompare(a.created_at);
    });
  }, [sleeveOrders, statusFilter, sortBy]);

  const pills: { id: "all" | "open" | "won" | "lost"; label: string }[] = [
    { id: "all", label: `All (${sleeveOrders.length})` },
    { id: "open", label: "Open" },
    { id: "won", label: "Won" },
    { id: "lost", label: "Lost" },
  ];

  return (
    <section className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="text-[18px] font-semibold tracking-[-0.015em] text-[var(--ink)]">
            Paper ledger
          </h2>
          <select
            aria-label="Filter by sleeve"
            value={sleeveFilter}
            onChange={(e) => {
              setSleeveFilter(e.target.value as LedgerSleeveId);
              setExpandedOrderId(null);
            }}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 text-[12px] font-medium text-[var(--ink)] "
          >
            <option value="S3_PURE_2STRIKE">S3-Pure 2-Strike (Primary)</option>
            <option value="S3_PURE_1STRIKE">S3-Pure 1-Strike (Shadow)</option>
            <option value="PORT_A_FILTERED_NO">Port A · Filtered NO</option>
            <option value="PORT_B_MARKET_CAL">Port B · M2 Market Cal</option>
          </select>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--surface)] p-0.5">
            {pills.map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={statusFilter === p.id}
                onClick={() => setStatusFilter(p.id)}
                className={`rounded-md px-3 py-1 text-[12px] font-medium transition-colors ${
                  statusFilter === p.id
                    ? "bg-[#0d0f12] text-white dark:bg-white dark:text-[#0d0f12]"
                    : "text-[var(--ink-secondary)] hover:text-[var(--ink)]"
                }`}
              >
                {p.label}
              </button>
            ))}
          </div>

          <select
            aria-label="Sort paper orders"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as "newest" | "edge" | "close")}
            className="h-8 rounded-lg border border-[var(--border)] bg-[var(--surface)] px-3 text-[12px] font-medium text-[var(--ink)] "
          >
            <option value="newest">Sort: Recent</option>
            <option value="edge">Sort: Highest edge</option>
            <option value="close">Sort: Soonest close</option>
          </select>
        </div>
      </div>

      {filtered.length === 0 ? (
        <div className="rounded-2xl border border-[var(--border)] bg-[var(--surface)] p-10 text-center">
          <ClipboardList className="mx-auto h-6 w-6 text-[var(--ink-muted)]" />
          <p className="mt-2 text-[14px] font-medium text-[var(--ink)]">
            No paper orders in this status
          </p>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-2xl border border-[var(--border)] bg-[var(--surface)]">
          <table className="w-full min-w-[920px] text-left text-[13px]">
            <thead>
              <tr className="border-b border-[var(--border)] bg-[var(--surface-subtle)] text-[11px] font-medium text-[var(--ink-muted)]">
                <th className="py-3 pl-4 pr-3">Film / Release</th>
                <th className="py-3 px-2">Contract</th>
                <th className="py-3 px-2">Model</th>
                <th className="py-3 px-2">Price + fee</th>
                <th className="py-3 px-2">Maker estimate</th>
                <th className="py-3 px-2">Edge (taker / maker)</th>
                <th className="py-3 px-2">Stake</th>
                <th className="py-3 px-2">Window</th>
                <th className="py-3 pl-2 pr-4 text-right">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)] tabular-nums">
              {filtered.map((o) => {
                const emb = embargoLabel(o.embargo_status);
                const isExpanded = expandedOrderId === o.order_id;
                const liveEv = eventByTicker.get(o.event_ticker);
                const heldSet = heldTickersByEvent.get(o.event_ticker) || new Set<string>();

                return (
                  <Fragment key={o.order_id}>
                    <tr
                      onClick={() =>
                        setExpandedOrderId(isExpanded ? null : o.order_id)
                      }
                      className="cursor-pointer transition-colors hover:bg-[var(--surface-subtle)]/70"
                    >
                      <td className="py-3.5 pl-4 pr-3" title={o.ticker}>
                        <div className="flex items-start gap-2">
                          <span className="mt-0.5 text-[var(--ink-muted)]">
                            {isExpanded ? (
                              <ChevronDown className="h-3.5 w-3.5" />
                            ) : (
                              <ChevronRight className="h-3.5 w-3.5" />
                            )}
                          </span>
                          <div>
                            <button type="button" aria-expanded={isExpanded}
                              className="text-left font-semibold text-[var(--ink)] hover:underline">
                              {o.movie_title}
                            </button>
                            <div className="text-[11px] text-[var(--ink-muted)]">
                              {o.release_date || "TBD"}
                            </div>
                          </div>
                        </div>
                      </td>
                      <td className="py-3.5 px-2">
                        <span
                          className={`rounded px-2 py-0.5 text-[11px] font-semibold ${
                            o.side === "NO"
                              ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                              : "bg-[var(--positive-bg)] text-[var(--positive)]"
                          }`}
                        >
                          {o.side} {o.side === "NO" ? "≤" : ">"}{o.strike}%
                        </span>
                      </td>
                      <td className="py-3.5 px-2 font-medium text-[var(--ink)]">
                        {fmtPct(o.model_prob, 1)}
                      </td>
                      <td className="py-3.5 px-2 text-[var(--ink)]">
                        {fmtCents(o.taker_price)}{" "}
                        <span className="text-[11px] text-[var(--ink-muted)]">
                          (+{fmtCents(o.taker_fee, 2)})
                        </span>
                      </td>
                      <td className="py-3.5 px-2 text-[var(--ink-secondary)]">
                        {fmtCents(o.maker_price)}
                      </td>
                      <td className="py-3.5 px-2 font-medium text-[var(--positive)]">
                        {fmtSignedCents(o.taker_edge)} / {fmtSignedCents(o.maker_edge)}
                      </td>
                      <td className="py-3.5 px-2">
                        <div className="flex items-center gap-1.5">
                          <span className="font-semibold text-[var(--ink)]">
                            {fmtUsd(o.stake_usd)}
                          </span>
                          {o.low_depth && (
                            <span
                              title={`Orderbook depth cap: ${o.executable_qty ?? "--"} / ${o.requested_qty ?? "--"} contracts (${o.fill_ratio !== null && o.fill_ratio !== undefined ? fmtPct(o.fill_ratio, 0) : "--"} fill)`}
                              className="rounded bg-[var(--warning-bg)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--warning)]"
                            >
                              Low depth
                            </span>
                          )}
                        </div>
                        <div className="text-[11px] text-[var(--ink-muted)]">
                          {o.n_contracts_taker.toFixed(1)}x ({fmtPct(o.stake_frac, 1)})
                        </div>
                      </td>
                      <td className="py-3.5 px-2 text-[12px] text-[var(--ink-secondary)]">
                        {emb.text}
                      </td>
                      <td className="py-3.5 pl-2 pr-4 text-right">
                        {o.status === "OPEN" ? (
                          <span className="inline-flex rounded-md border border-[var(--border-strong)] px-2 py-0.5 text-[11px] font-medium text-[var(--ink-secondary)]">
                            Open
                          </span>
                        ) : (
                          <div>
                            <span
                              className="inline-flex rounded-md px-2 py-0.5 text-[11px] font-semibold"
                              style={{
                                backgroundColor:
                                  o.status === "SETTLED_WIN"
                                    ? "var(--lime)"
                                    : "var(--negative-bg)",
                                color:
                                  o.status === "SETTLED_WIN"
                                    ? "#0a1806"
                                    : "var(--negative)",
                              }}
                            >
                              {o.status === "SETTLED_WIN" ? "Won" : "Lost"}
                              {o.actual_rt_score !== null ? ` (${o.actual_rt_score}%)` : ""}
                            </span>
                            <div
                              className="mt-0.5 text-[12px] font-semibold"
                              style={{
                                color:
                                  (o.pnl_taker_usd ?? 0) >= 0
                                    ? "var(--positive)"
                                    : "var(--negative)",
                              }}
                            >
                              {fmtSignedUsd(o.pnl_taker_usd)}
                            </div>
                          </div>
                        )}
                      </td>
                    </tr>

                    {/* Expanded inline strike ladder & EV comparison for this movie */}
                    {isExpanded && (
                      <tr>
                        <td
                          colSpan={9}
                          className="bg-[var(--surface-subtle)] px-5 py-4"
                        >
                          {!liveEv || liveEv.strikes.length === 0 ? (
                            <div className="text-[12px] text-[var(--ink-muted)]">
                              Live strike ladder is no longer active for {o.movie_title}.
                            </div>
                          ) : (
                            <div className="space-y-2.5">
                              <div className="flex flex-wrap items-center justify-between gap-2 text-[12px]">
                                <span className="font-semibold text-[var(--ink)]">
                                  {o.movie_title} strike ladder &amp; EV ({liveEv.strikes.length} strikes)
                                </span>
                                <span className="text-[var(--ink-secondary)] tabular-nums">
                                  Market implied {liveEv.mkt_implied_mean?.toFixed(1) ?? "--"}% · Base {liveEv.p_ens_mean?.toFixed(1) ?? "--"}%
                                </span>
                              </div>

                              <div className="overflow-x-auto rounded-xl border border-[var(--border)] bg-[var(--surface)]">
                                <table className="w-full min-w-[700px] text-left text-[12px]">
                                  <thead>
                                    <tr className="border-b border-[var(--border)] text-[11px] font-medium text-[var(--ink-muted)]">
                                      <th className="py-2 pl-3 pr-2">Strike</th>
                                      <th className="py-2 px-2">YES Bid / Ask</th>
                                      <th className="py-2 px-2">Model YES</th>
                                      <th className="py-2 px-2">Side</th>
                                      <th className="py-2 px-2">Taker (Edge)</th>
                                      <th className="py-2 px-2">Expected return</th>
                                      <th className="py-2 px-2">Maker estimate (edge)</th>
                                      <th className="py-2 pl-2 pr-3 text-right">Status</th>
                                    </tr>
                                  </thead>
                                  <tbody className="divide-y divide-[var(--border)] tabular-nums">
                                    {liveEv.strikes.map((s) => {
                                      const isHeld = heldSet.has(s.ticker);
                                      const eff = Math.max(s.taker_cost + s.taker_fee, 0.01);
                                      const evRoi = s.taker_edge / eff;
                                      return (
                                        <tr
                                          key={s.ticker}
                                          title={s.ticker}
                                          style={
                                            isHeld
                                              ? { backgroundColor: "var(--positive-bg)" }
                                              : undefined
                                          }
                                        >
                                          <td className="py-2 pl-3 pr-2 font-semibold text-[var(--ink)]">
                                            &gt;{s.strike}%
                                            {isHeld && (
                                              <span className="ml-2 rounded bg-[#0d0f12] px-1.5 py-0.5 text-[10px] font-semibold text-[#96ed6b] dark:bg-white dark:text-[#0d0f12]">
                                                Held
                                              </span>
                                            )}
                                          </td>
                                          <td className="py-2 px-2 text-[var(--ink)]">
                                            {fmtCents(s.yes_bid, 0)} / {fmtCents(s.yes_ask, 0)}
                                          </td>
                                          <td className="py-2 px-2 font-medium text-[var(--ink)]">
                                            {fmtPct(s.p_regime_a, 1)}
                                          </td>
                                          <td className="py-2 px-2">
                                            <span
                                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                                s.best_side === "NO"
                                                  ? "bg-[var(--negative-bg)] text-[var(--negative)]"
                                                  : "bg-[var(--positive-bg)] text-[var(--positive)]"
                                              }`}
                                            >
                                              {s.best_side}
                                            </span>
                                          </td>
                                          <td className="py-2 px-2">
                                            <span className="text-[var(--ink)]">
                                              {fmtCents(s.taker_cost)}
                                            </span>{" "}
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
                                          <td
                                            className="py-2 px-2 font-medium"
                                            style={{
                                              color:
                                                evRoi > 0
                                                  ? "var(--positive)"
                                                  : "var(--ink-muted)",
                                            }}
                                          >
                                            {evRoi > 0 ? "+" : ""}
                                            {fmtPct(evRoi, 1)}
                                          </td>
                                          <td className="py-2 px-2 text-[var(--ink-secondary)]">
                                            {fmtCents(s.maker_cost)} ({fmtSignedCents(s.maker_edge)})
                                          </td>
                                          <td className="py-2 pl-2 pr-3 text-right">
                                            {isHeld ? (
                                              <span className="font-semibold text-[var(--positive)]">
                                                Active position
                                              </span>
                                            ) : s.s3_eligible ? (
                                              <span className="text-[var(--ink-secondary)]">
                                                Eligible ({fmtUsd(s.kelly_stake_usd)})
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
                        </td>
                      </tr>
                    )}
                  </Fragment>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
