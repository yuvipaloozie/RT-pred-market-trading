"use client";

import { useEffect, useState } from "react";
import { HistoricalTradesView } from "./HistoricalTradesView";
import { VariantComparison, type VariantReport } from "./VariantComparison";
import { VetoStudy, type VetoReport } from "./VetoStudy";
import { SizingStudy, type SizingReport } from "./SizingStudy";
import { DynamicStudy, type DynamicReport } from "./DynamicStudy";
import { OverlayStudy, type OverlayReport } from "./OverlayStudy";
import { EarlyStudy, type EarlyReport } from "./EarlyStudy";
import { ReadingGuide } from "./ReadingGuide";
import type { ResearchSummary } from "../lib/types";

const studies = {
  early: "Predicting overpriced YES contracts",
  overlays: "Film forecasts and A2 stake sizes",
  dynamic: "S3 daily entry and market coverage",
  sizing: "Smaller stakes on fixed dates",
  veto: "Skipping trades with a model veto",
  variants: "Four NO strategies",
  research: "Phase 6 equity and trade history",
};
export type Study = keyof typeof studies;

export function StudyPanel({ selected, onChange }: { selected: Study; onChange: (study: Study) => void }) {
  const [version, setVersion] = useState(0);
  return (
    <>
      <div className="mb-5 flex flex-wrap items-center justify-between gap-x-4 border-b border-[var(--border)] pb-2">
        <label className="flex min-w-0 flex-wrap items-center gap-2 text-sm font-semibold">
          Backtest study
          <select aria-label="Backtest study" value={selected}
            onChange={e => onChange(e.target.value as Study)}
            className="max-w-full rounded-lg border border-[var(--border-strong)] bg-[var(--surface)] px-3 py-2 text-sm font-medium">
            {Object.entries(studies).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
          </select>
        </label>
        <ReadingGuide tab="history" />
      </div>
      <StudyResult key={selected + version} study={selected} retry={() => setVersion(v => v + 1)} />
    </>
  );
}

function StudyResult({ study, retry }: { study: Study; retry: () => void }) {
  const [report, setReport] = useState<unknown>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    fetch("/api/" + study, { cache: "no-store", signal: controller.signal }).then(async response => {
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Study unavailable");
      setReport(data);
    }).catch(e => {
      if (!controller.signal.aborted) setError(e.message);
    });
    return () => controller.abort();
  }, [study]);
  if (error) return <p role="alert">{error} <button onClick={retry} className="underline">Retry</button></p>;
  if (!report) return <p role="status">Loading {studies[study]}…</p>;
  switch (study) {
    case "early": return <EarlyStudy report={report as EarlyReport} />;
    case "overlays": return <OverlayStudy report={report as OverlayReport} />;
    case "dynamic": return <DynamicStudy report={report as DynamicReport} />;
    case "sizing": return <SizingStudy report={report as SizingReport} />;
    case "veto": return <VetoStudy report={report as VetoReport} />;
    case "variants": return <VariantComparison report={report as VariantReport} />;
    case "research": return <HistoricalTradesView research={report as ResearchSummary} />;
  }
}
