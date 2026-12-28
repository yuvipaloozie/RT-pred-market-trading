"use client";

import { useEffect, useState } from "react";
import { HistoricalTradesView } from "./HistoricalTradesView";
import { VariantComparison, type VariantReport } from "./VariantComparison";
import { VetoStudy, type VetoReport } from "./VetoStudy";
import { SizingStudy, type SizingReport } from "./SizingStudy";
import { DynamicStudy, type DynamicReport } from "./DynamicStudy";
import { OverlayStudy, type OverlayReport } from "./OverlayStudy";
import { EarlyStudy, type EarlyReport } from "./EarlyStudy";
import { Tearsheets, type TearsheetsReport } from "./Tearsheets";
import { RiskStudy, type RiskReport } from "./RiskStudy";
import { ExitStudy, type ExitReport } from "./ExitStudy";
import { MLAttribution } from "./MLAttribution";
import { ReadingGuide } from "./ReadingGuide";
import type { ResearchSummary } from "../lib/types";

const studies = {
  tearsheets: "Performance",
  attribution: "ML selection vs half Kelly sizing",
  exits: "Early exits and capital recycling",
  risk: "Calibration, sizing and stress tests",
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
  const [expanded, setExpanded] = useState(false);
  const main = ["tearsheets", "attribution", "exits", "risk"] as const;
  const earlier = ["early", "overlays", "dynamic", "sizing", "veto", "variants", "research"] as const;
  const labels: Record<Study, string> = {
    tearsheets: "Performance", attribution: "ML vs sizing", exits: "Exits", risk: "Risk",
    early: "YES pricing", overlays: "ML sizing", dynamic: "Daily entry",
    sizing: "Fixed sizing", veto: "Model veto", variants: "NO rules", research: "Trade history",
  };
  const button = (key: Study) => (
    <button key={key} type="button" title={studies[key]} aria-pressed={selected===key}
      onClick={()=>onChange(key)}>{labels[key]}</button>
  );
  return (
    <>
      <div className="mb-4 flex flex-wrap items-center justify-between gap-x-2 border-b border-[var(--border)] pb-1">
        <div className="study-tabs flex flex-wrap gap-1" role="group" aria-label="Backtest study">
          {main.map(button)}
          <button type="button" aria-controls="earlier" aria-expanded={expanded} onClick={()=>setExpanded(!expanded)}>
            More{!expanded && earlier.some(k=>k===selected) && " · "+labels[selected]} {expanded?"−":"+"}
          </button>
          <div id="earlier" className="basis-full" hidden={!expanded}>{earlier.map(button)}</div>
        </div>
        <ReadingGuide tab="history" />
      </div>
      {selected==="attribution" ? <MLAttribution/> : <StudyResult key={selected + version} study={selected} retry={() => setVersion(v => v + 1)} />}
    </>
  );
}

function StudyResult({ study, retry }: { study: Exclude<Study,"attribution">; retry: () => void }) {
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
    case "tearsheets": return <Tearsheets report={report as TearsheetsReport} />;
    case "exits": return <ExitStudy report={report as ExitReport} />;
    case "risk": return <RiskStudy report={report as RiskReport} />;
    case "early": return <EarlyStudy report={report as EarlyReport} />;
    case "overlays": return <OverlayStudy report={report as OverlayReport} />;
    case "dynamic": return <DynamicStudy report={report as DynamicReport} />;
    case "sizing": return <SizingStudy report={report as SizingReport} />;
    case "veto": return <VetoStudy report={report as VetoReport} />;
    case "variants": return <VariantComparison report={report as VariantReport} />;
    case "research": return <HistoricalTradesView research={report as ResearchSummary} />;
  }
}
