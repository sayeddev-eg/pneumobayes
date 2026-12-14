import React from "react";
import type { DecisionZone } from "../../types/diagnosis";

interface DecisionGaugeProps {
  prior: number | null;
  posterior: number | null;
  decisionZone: DecisionZone | null;
  decisionLabel: string | null;
  latencyMs?: number;
}

export const DecisionGauge: React.FC<DecisionGaugeProps> = ({
  prior,
  posterior,
  decisionZone,
  latencyMs,
}) => {
  const effectivePrior = prior ?? 0.5;
  const effectivePost = posterior ?? effectivePrior;
  const delta = effectivePost - effectivePrior;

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
  const priorPct = Math.max(3, Math.min(97, effectivePrior * 100));
  const postPct = Math.max(3, Math.min(97, effectivePost * 100));
  const isClose = Math.abs(postPct - priorPct) < 15;
  const priorOffsetPx = isClose ? (priorPct <= postPct ? -34 : 34) : 0;
  const postOffsetPx = isClose ? (postPct >= priorPct ? 34 : -34) : 0;

  return (
    <div className="bg-[#0E131D] border-b border-[#1E2736] px-5 pt-4 pb-3.5 shrink-0 select-none">
      <div className="flex items-center justify-between pb-2.5 mb-3 border-b border-[#1E2736]">
        <span className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC]">
          BAYESIAN DECISION ENGINE
        </span>
        {typeof latencyMs === "number" && (
          <span className="text-[10px] font-mono text-[#8B949E] tabular-nums">
            Update: {latencyMs.toFixed(2)} ms
          </span>
        )}
      </div>

      {prior === null || activeZone === null ? (
        <div className="py-5 text-center border border-[#1E2736] rounded bg-[#090D14] text-[12px] text-[#8B949E]">
          Select or upload a radiograph to initialize the Bayesian decision gauge.
        </div>
      ) : (
        <>
          <div className="text-[12px] font-medium text-[#C9D1D9] mb-1.5">
            Diagnostic Assessment &amp; Decision Gauge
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
                CNN Prior {(effectivePrior * 100).toFixed(1)}% ({delta >= 0 ? "+" : ""}
                {(delta * 100).toFixed(1)}% clinical symptom update)
              </div>
            </div>
          </div>

          {/* 1D Rounded-Full Decision Bar with Floating Callout Pins Above */}
          <div className="relative pt-11 pb-1 px-1">
            {/* Floating Callout: CNN Prior */}
            <div
              className="absolute top-0 -translate-x-1/2 flex flex-col items-center transition-all duration-200 pointer-events-none"
              style={{ left: `${priorPct}%` }}
            >
              <div
                style={{ transform: `translateX(${priorOffsetPx}px)` }}
                className="text-center leading-tight mb-1 whitespace-nowrap"
              >
                <div className="text-[10px] font-medium text-[#8B949E]">CNN Prior</div>
                <div className="text-[10px] font-mono font-semibold text-[#C9D1D9] tabular-nums">
                  ({(effectivePrior * 100).toFixed(1)}%)
                </div>
              </div>
              <div className="w-[1px] h-3.5 bg-[#8B949E]/70" />
            </div>

            {/* Floating Callout: Posterior P(H|E) */}
            <div
              className="absolute top-0 -translate-x-1/2 flex flex-col items-center transition-all duration-200 pointer-events-none z-10"
              style={{ left: `${postPct}%` }}
            >
              <div
                style={{ transform: `translateX(${postOffsetPx}px)` }}
                className="text-center leading-tight mb-1 whitespace-nowrap"
              >
                <div className="text-[10px] font-medium text-[#38BDF8]">Posterior</div>
                <div className="text-[10px] font-mono font-semibold text-[#38BDF8] tabular-nums">
                  P(H|E) = {(effectivePost * 100).toFixed(1)}%
                </div>
              </div>
              <div className="w-[1.5px] h-3.5 bg-[#38BDF8]" />
            </div>

            {/* Rounded Pill Track */}
            <div className="relative w-full h-3.5 rounded-full overflow-hidden flex border border-[#1E2736]">
              <div className="w-[40%] h-full bg-[#10B981]" />
              <div
                className="w-[20%] h-full bg-[#78350F]"
                style={{
                  backgroundImage:
                    "repeating-linear-gradient(45deg, #D97706 0px, #D97706 3px, #451A03 3px, #451A03 7px)",
                }}
              />
              <div className="w-[40%] h-full bg-[#EF4444]" />
            </div>

            {/* Center 50% Dashed Vertical Line */}
            <div
              className="absolute top-[38px] h-6 w-[1px] border-l border-dashed border-[#C9D1D9]/80 pointer-events-none"
              style={{ left: "50%" }}
            />

            {/* Markers on the Track */}
            <div
              className="absolute top-[45px] -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-[#090D14] border-2 border-[#C9D1D9] transition-all duration-200 pointer-events-none"
              style={{ left: `${priorPct}%` }}
            />
            <div
              className="absolute top-[44px] -translate-x-1/2 w-4 h-4 rounded-full bg-[#0284C7] border-2 border-[#7DD3FC] transition-all duration-200 pointer-events-none z-10"
              style={{ left: `${postPct}%` }}
            />

            {/* Bottom Zone Labels */}
            <div className="relative grid grid-cols-10 mt-2 text-[10px] font-mono leading-tight">
              <div className="col-span-4 flex items-start justify-between pr-4">
                <span className="text-[#8B949E]">0%</span>
                <div className="text-center">
                  <div className="text-[#3FB950] font-sans font-medium">Normal</div>
                  <div className="text-[#8B949E] text-[9px]">(0–40%)</div>
                </div>
                <span />
              </div>

              <div className="col-span-2 text-center">
                <div className="text-[#D29922] font-sans font-medium">
                  Uncertainty Band
                </div>
                <div className="text-[#8B949E] text-[9px]">(40–60%)</div>
                <div className="text-[#8B949E] text-[9px] mt-1">
                  g₁ = g₂ (0.50)
                </div>
              </div>

              <div className="col-span-4 flex items-start justify-between pl-4">
                <span />
                <div className="text-center">
                  <div className="text-[#F85149] font-sans font-medium">Pneumonia</div>
                  <div className="text-[#8B949E] text-[9px]">(60–100%)</div>
                </div>
                <span className="text-[#8B949E]">100%</span>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
};
