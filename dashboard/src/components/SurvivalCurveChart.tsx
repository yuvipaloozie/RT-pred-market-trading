"use client";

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
import type { LiveStrike } from "../lib/types";
import { fmtSignedCents } from "../lib/format";

interface SurvivalCurveChartProps {
  strikes: LiveStrike[];
  bestTicker: string | null;
  mktImpliedMean: number | null;
  ensMean: number | null;
}

export function SurvivalCurveChart({
  strikes,
  bestTicker,
  mktImpliedMean,
  ensMean,
}: SurvivalCurveChartProps) {
  const data = strikes.map((s) => ({
    strike: s.strike,
    market: Number((s.mid_price * 100).toFixed(1)),
    regimeA: Number((s.p_regime_a * 100).toFixed(1)),
    baseEnsemble: Number(((0.6 * s.p_catboost + 0.4 * s.p_ridge) * 100).toFixed(1)),
    takerEdge: s.taker_edge,
    bestSide: s.best_side,
  }));

  const bestStrike = strikes.find((s) => s.ticker === bestTicker);

  return (
    <div className="mb-4 rounded-xl border border-[var(--border)] bg-[var(--surface)] p-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h3 className="text-[13px] font-semibold text-[var(--ink)]">
          Survival curve: P(RT &gt; K)
        </h3>

        <div className="flex flex-wrap items-center gap-4 text-[11px] font-medium text-[var(--ink-secondary)]">
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded-full bg-[var(--ink)]" />
            Kalshi mid ({mktImpliedMean?.toFixed(1) ?? "--"}%)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 rounded-full bg-[var(--positive-bright)]" />
            S3 Regime A
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="h-0.5 w-4 border-t-2 border-dashed border-[var(--ink-muted)]" />
            Base ({ensMean?.toFixed(1) ?? "--"}%)
          </span>
        </div>
      </div>

      <div className="mt-3 h-[175px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={data} margin={{ top: 14, right: 16, left: -8, bottom: 0 }}>
            <CartesianGrid
              stroke="var(--chart-grid)"
              strokeDasharray="2 3"
              vertical={false}
            />
            <XAxis
              dataKey="strike"
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
              tickLine={false}
              axisLine={false}
            />
            <YAxis
              domain={[0, 100]}
              tickFormatter={(v) => `${v}%`}
              tick={{ fontSize: 11, fill: "var(--ink-muted)" }}
              tickLine={false}
              axisLine={false}
              width={42}
            />
            <Tooltip
              contentStyle={{
                backgroundColor: "var(--surface)",
                borderColor: "var(--border-strong)",
                borderRadius: "10px",
                fontSize: "12px",
                color: "var(--ink)",
              }}
              labelFormatter={(strikeVal, payload) => {
                const pt = payload?.[0]?.payload;
                return pt
                  ? `Strike >${strikeVal}% · ${pt.bestSide} edge ${fmtSignedCents(pt.takerEdge)}`
                  : `Strike >${strikeVal}%`;
              }}
              formatter={(value: unknown, name: unknown) => {
                const label =
                  name === "market"
                    ? "Kalshi mid"
                    : name === "regimeA"
                      ? "S3 Regime A"
                      : "Base ensemble";
                return [`${value}%`, label];
              }}
            />
            {bestStrike && (
              <ReferenceLine
                x={bestStrike.strike}
                stroke="var(--positive-bright)"
                strokeDasharray="3 3"
                label={{
                  value: `${bestStrike.best_side} ${bestStrike.best_side === "NO" ? "≤" : ">"}${bestStrike.strike}%`,
                  position: "insideTopRight",
                  fill: "var(--positive)",
                  fontSize: 11,
                }}
              />
            )}
            <Line
              type="monotone"
              dataKey="market"
              stroke="var(--ink)"
              strokeWidth={1.75}
              dot={{ r: 2.5, fill: "var(--ink)" }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="regimeA"
              stroke="var(--positive-bright)"
              strokeWidth={2.4}
              dot={{ r: 3, fill: "var(--positive-bright)" }}
              isAnimationActive={false}
            />
            <Line
              type="monotone"
              dataKey="baseEnsemble"
              stroke="var(--ink-muted)"
              strokeWidth={1.5}
              strokeDasharray="4 4"
              dot={false}
              isAnimationActive={false}
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  );
}
