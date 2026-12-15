import React from "react";
import type { DecisionMode, DecisionZone } from "../../types/diagnosis";

interface DecisionGaugeProps {
  imagePosterior: number | null;
  posterior: number | null;
  decisionZone: DecisionZone | null;
  decisionLabel: string | null;
  decisionBoundary?: number;
  uncertaintyBand?: [number, number];
  decisionMode?: DecisionMode;
  lossCosts?: { false_alarm: number; miss: number } | null;
  disclaimer?: string;
  latencyMs?: number;
}

const DEFAULT_DISCLAIMER = "Research prototype. Not for clinical use.";

export const DecisionGauge: React.FC<DecisionGaugeProps> = ({
  imagePosterior,
  posterior,
  decisionZone,
  decisionBoundary = 1 / 6,
  uncertaintyBand = [1 / 6 - 0.05, 1 / 6 + 0.05],
  decisionMode = "loss",
  lossCosts,
  disclaimer,
  latencyMs,
}) => {
  const effectiveImageP = imagePosterior ?? 0.5;
  const effectivePost = posterior ?? effectiveImageP;
  const delta = effectivePost - effectiveImageP;

  const bandLowPct = Math.max(0, Math.min(100, uncertaintyBand[0] * 100));
  const bandHighPct = Math.max(bandLowPct, Math.min(100, uncertaintyBand[1] * 100));
  const thresholdPct = Math.max(0, Math.min(100, decisionBoundary * 100));

  const zoneConfig: Record<
    DecisionZone,
    {
      badgeBg: string;
      badgeBorder: string;
      textColor: string;
      shortTitle: string;
    }
  > = {
    NORMAL: {
      badgeBg: "bg-[#0D2818]",
      badgeBorder: "border-[#238636]",
      textColor: "text-[#3FB950]",
      shortTitle: "Normal Scan",
    },
    UNCERTAIN: {
      badgeBg: "bg-[#2D210F]",
      badgeBorder: "border-[#D29922]",
      textColor: "text-[#D29922]",
      shortTitle: "Uncertain — Physician Review",
    },
    PNEUMONIA: {
      badgeBg: "bg-[#321418]",
      badgeBorder: "border-[#F85149]/60",
      textColor: "text-[#F85149]",
      shortTitle: "Pneumonia Detected",
    },
  };

  const activeZone = decisionZone ? zoneConfig[decisionZone] : null;
  const imagePct = Math.max(3, Math.min(97, effectiveImageP * 100));
  const postPct = Math.max(3, Math.min(97, effectivePost * 100));
  const isClose = Math.abs(postPct - imagePct) < 16;
  const imageOffsetPx = isClose ? (imagePct <= postPct ? -36 : 36) : 0;
  const postOffsetPx = isClose ? (postPct >= imagePct ? 36 : -36) : 0;

  const thresholdDesc =
    decisionMode === "loss" && lossCosts
      ? `Loss threshold ${thresholdPct.toFixed(1)}% (C_fa=${lossCosts.false_alarm}:C_miss=${lossCosts.miss})`
      : decisionMode === "loss"
      ? `Loss threshold ${thresholdPct.toFixed(1)}%`
      : `Fixed boundary (${thresholdPct.toFixed(0)}%)`;

  return (
    <div className="bg-[#0E131D] border-b border-[#1E2736] px-5 pt-4 pb-3 shrink-0 select-none">
      <div className="flex items-center justify-between pb-2.5 mb-2.5 border-b border-[#1E2736]">
        <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC]">
          BAYESIAN DECISION ENGINE
        </span>
        {typeof latencyMs === "number" && (
          <span className="text-[10px] font-mono text-[#8B949E] tabular-nums">
            Update: {latencyMs.toFixed(2)} ms
          </span>
        )}
      </div>

      {imagePosterior === null || activeZone === null ? (
        <div className="py-5 text-center border border-[#1E2736] rounded bg-[#090D14] text-[12px] text-[#8B949E]">
          Select or upload a radiograph to compute P(H|E0) and Bayesian updates.
        </div>
      ) : (
        <>
          <div className="flex items-center justify-between gap-2 mb-1.5">
            <span className="text-[12px] font-medium text-[#C9D1D9]">
              Normative Posterior &amp; Decision Threshold
            </span>
            <span className="text-[10px] font-mono text-[#D29922]">
              {disclaimer ?? DEFAULT_DISCLAIMER}
            </span>
          </div>

          <div className="flex items-center gap-3.5 mb-3">
            <span className="font-mono text-[34px] leading-none font-bold text-[#F0F6FC] tabular-nums">
              {(effectivePost * 100).toFixed(1)}%
            </span>

            <div>
              <span
                className={`inline-block px-2 py-0.5 rounded text-[11px] font-semibold border ${activeZone.badgeBg} ${activeZone.badgeBorder} ${activeZone.textColor}`}
              >
                {activeZone.shortTitle}
              </span>
              <div className="text-[11px] text-[#8B949E] font-mono tabular-nums mt-1">
                CNN P(H|E0) {(effectiveImageP * 100).toFixed(1)}% (
                {delta >= 0 ? "+" : ""}
                {(delta * 100).toFixed(1)}% symptom update)
              </div>
            </div>
          </div>

          {/* 1D Rounded-Full Decision Bar with Floating Callout Pins Above */}
          <div className="relative pt-11 pb-1 px-1">
            {/* Floating Callout: Image Posterior P(H|E0) */}
            <div
              className="absolute top-0 -translate-x-1/2 flex flex-col items-center transition-all duration-200 pointer-events-none"
              style={{ left: `${imagePct}%` }}
            >
              <div
                style={{ transform: `translateX(${imageOffsetPx}px)` }}
                className="text-center leading-tight mb-1 whitespace-nowrap"
              >
                <div className="text-[10px] font-medium text-[#8B949E]">
                  CNN P(H|E0)
                </div>
                <div className="text-[10px] font-mono font-semibold text-[#C9D1D9] tabular-nums">
                  ({(effectiveImageP * 100).toFixed(1)}%)
                </div>
              </div>
              <div className="w-[1px] h-3.5 bg-[#8B949E]/70" />
            </div>

            {/* Floating Callout: Posterior P(H|E0..En) */}
            <div
              className="absolute top-0 -translate-x-1/2 flex flex-col items-center transition-all duration-200 pointer-events-none z-10"
              style={{ left: `${postPct}%` }}
            >
              <div
                style={{ transform: `translateX(${postOffsetPx}px)` }}
                className="text-center leading-tight mb-1 whitespace-nowrap"
              >
                <div className="text-[10px] font-medium text-[#38BDF8]">
                  Posterior
                </div>
                <div className="text-[10px] font-mono font-semibold text-[#38BDF8] tabular-nums">
                  P(H|E) = {(effectivePost * 100).toFixed(1)}%
                </div>
              </div>
              <div className="w-[1.5px] h-3.5 bg-[#38BDF8]" />
            </div>

            {/* Dynamic Rounded Pill Track */}
            <div className="relative w-full h-3.5 rounded-full overflow-hidden flex border border-[#1E2736]">
              <div
                className="h-full bg-[#10B981]"
                style={{ width: `${bandLowPct}%` }}
              />
              <div
                className="h-full bg-[#78350F]"
                style={{
                  width: `${bandHighPct - bandLowPct}%`,
                  backgroundImage:
                    "repeating-linear-gradient(45deg, #D97706 0px, #D97706 3px, #451A03 3px, #451A03 7px)",
                }}
              />
              <div
                className="h-full bg-[#EF4444]"
                style={{ width: `${100 - bandHighPct}%` }}
              />
            </div>

            {/* Threshold Dashed Vertical Line */}
            <div
              className="absolute top-[38px] h-6 w-[1px] border-l border-dashed border-[#C9D1D9]/80 pointer-events-none"
              style={{ left: `${thresholdPct}%` }}
            />

            {/* Markers on the Track */}
            <div
              className="absolute top-[45px] -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-[#090D14] border-2 border-[#C9D1D9] transition-all duration-200 pointer-events-none"
              style={{ left: `${imagePct}%` }}
            />
            <div
              className="absolute top-[44px] -translate-x-1/2 w-4 h-4 rounded-full bg-[#0284C7] border-2 border-[#7DD3FC] transition-all duration-200 pointer-events-none z-10"
              style={{ left: `${postPct}%` }}
            />

            {/* Bottom Zone Legend */}
            <div className="flex items-center justify-between mt-2.5 text-[10px] font-mono tabular-nums text-[#8B949E]">
              <span>0%</span>
              <span className="text-[#3FB950]">
                Normal (&lt;{bandLowPct.toFixed(1)}%)
              </span>
              <span className="text-[#D29922]">
                Review ({bandLowPct.toFixed(1)}–{bandHighPct.toFixed(1)}%)
              </span>
              <span className="text-[#F85149]">
                Pneumonia (&gt;{bandHighPct.toFixed(1)}%)
              </span>
              <span>100%</span>
            </div>

            <div className="text-center text-[10px] font-mono text-[#8B949E] mt-1 tabular-nums">
              {thresholdDesc}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
