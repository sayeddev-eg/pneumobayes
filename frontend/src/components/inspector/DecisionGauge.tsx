import React, { useEffect, useState } from "react";
import { motion, useSpring } from "framer-motion";
import { AlertCircle, CheckCircle2, ShieldAlert } from "lucide-react";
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

  const springPct = useSpring(effectivePost * 100, {
    stiffness: 180,
    damping: 26,
  });
  const [displayPct, setDisplayPct] = useState<number>(effectivePost * 100);

  useEffect(() => {
    springPct.set(effectivePost * 100);
  }, [effectivePost, springPct]);

  useEffect(() => {
    const unsub = springPct.on("change", (v) => setDisplayPct(v));
    return unsub;
  }, [springPct]);

  const bandLowPct = Math.max(0, Math.min(100, uncertaintyBand[0] * 100));
  const bandHighPct = Math.max(bandLowPct, Math.min(100, uncertaintyBand[1] * 100));
  const thresholdPct = Math.max(0, Math.min(100, decisionBoundary * 100));

  const zoneStyles: Record<
    DecisionZone,
    {
      pill: string;
      title: string;
      icon: React.ReactNode;
    }
  > = {
    NORMAL: {
      pill: "bg-[#173D36] text-[#6EE7B7] border-[#34D399]/40",
      title: "Low Risk (Normal)",
      icon: <CheckCircle2 size={14} />,
    },
    UNCERTAIN: {
      pill: "bg-[#3D3520] text-[#FDE68A] border-[#FBBF24]/40",
      title: "Review Required",
      icon: <AlertCircle size={14} />,
    },
    PNEUMONIA: {
      pill: "bg-[#432431] text-[#FDA4AF] border-[#FB7185]/45",
      title: "Pneumonia Flagged",
      icon: <ShieldAlert size={14} />,
    },
  };

  const activeZone = decisionZone ? zoneStyles[decisionZone] : null;
  const imagePct = Math.max(2, Math.min(98, effectiveImageP * 100));
  const postPct = Math.max(2, Math.min(98, effectivePost * 100));

  const thresholdDesc =
    decisionMode === "loss" && lossCosts
      ? `Loss-matrix threshold ${thresholdPct.toFixed(1)}% (C_fa ${lossCosts.false_alarm} : C_miss ${lossCosts.miss})`
      : decisionMode === "loss"
      ? `Loss-matrix threshold ${thresholdPct.toFixed(1)}%`
      : `Fixed decision boundary (${thresholdPct.toFixed(0)}%)`;

  return (
    <div className="glass-card rounded-2xl p-5 shrink-0 select-none">
      <div className="flex items-center justify-between gap-2 flex-wrap mb-3">
        <span className="text-xs font-semibold uppercase tracking-wider text-[#9FB0C7]">
          Normative Posterior
        </span>
        <div className="flex items-center gap-2.5">
          {typeof latencyMs === "number" && (
            <span className="text-[11px] font-mono text-[#9FB0C7] tabular-nums">
              {latencyMs.toFixed(2)} ms
            </span>
          )}
          <span className="text-[11px] font-medium text-[#FDE68A]">
            {disclaimer ?? DEFAULT_DISCLAIMER}
          </span>
        </div>
      </div>

      {imagePosterior === null || activeZone === null ? (
        <div className="py-6 text-center rounded-xl border border-dashed border-[#3E4F69] bg-[#1F2A3B]/60 text-xs text-[#9FB0C7]">
          Select or upload a radiograph to compute P(H | E0).
        </div>
      ) : (
        <>
          <div className="flex items-end justify-between gap-4 flex-wrap mb-4">
            <div className="flex items-baseline gap-3 flex-wrap">
              <span className="font-mono text-4xl sm:text-[42px] leading-none font-bold text-[#F1F5F9] tabular-nums tracking-tight">
                {displayPct.toFixed(1)}%
              </span>
              <span className="text-xs font-mono text-[#CBD5E1] tabular-nums">
                CNN P(H|E0): {(effectiveImageP * 100).toFixed(1)}%{" "}
                <span
                  className={
                    delta > 0.001
                      ? "text-[#7DD3FC]"
                      : delta < -0.001
                      ? "text-[#6EE7B7]"
                      : "text-[#9FB0C7]"
                  }
                >
                  ({delta >= 0 ? "+" : ""}
                  {(delta * 100).toFixed(1)}%)
                </span>
              </span>
            </div>

            <motion.span
              key={decisionZone}
              initial={{ scale: 0.92, opacity: 0.6 }}
              animate={{ scale: 1, opacity: 1 }}
              transition={{ type: "spring", stiffness: 360, damping: 24 }}
              className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-semibold border ${activeZone.pill}`}
            >
              {activeZone.icon}
              <span>{activeZone.title}</span>
            </motion.span>
          </div>

          {/* Animated Decision Track */}
          <div className="relative pt-7 pb-1">
            <motion.div
              animate={{ left: `${postPct}%` }}
              transition={{ type: "spring", stiffness: 260, damping: 26 }}
              className="absolute top-0 -translate-x-1/2 pointer-events-none z-10"
            >
              <span className="px-2.5 py-0.5 rounded-full bg-[#1F2A3B] border border-[#38BDF8]/60 text-[10px] font-mono font-semibold text-[#7DD3FC] whitespace-nowrap tabular-nums">
                P(H|E) {(effectivePost * 100).toFixed(1)}%
              </span>
            </motion.div>

            {/* Harmonized Semantic Track */}
            <div className="relative w-full h-3 rounded-full overflow-hidden flex bg-[#1F2A3B] ring-1 ring-[#3E4F69]">
              <div
                className="h-full bg-[#34D399]"
                style={{ width: `${bandLowPct}%` }}
              />
              <div
                className="h-full bg-[#FBBF24]"
                style={{ width: `${bandHighPct - bandLowPct}%` }}
              />
              <div
                className="h-full bg-[#FB7185]"
                style={{ width: `${100 - bandHighPct}%` }}
              />
            </div>

            {/* Threshold Tick */}
            <div
              className="absolute top-[25px] h-5 w-[1.5px] bg-[#F1F5F9] pointer-events-none"
              style={{ left: `${thresholdPct}%` }}
            />

            {/* CNN P(H|E0) Marker */}
            <motion.div
              animate={{ left: `${imagePct}%` }}
              transition={{ type: "spring", stiffness: 260, damping: 26 }}
              className="absolute top-[28px] -translate-x-1/2 w-3.5 h-3.5 rounded-full bg-[#1E2736] border-2 border-[#F1F5F9] pointer-events-none"
            />

            {/* Live Posterior Marker */}
            <motion.div
              animate={{ left: `${postPct}%` }}
              transition={{ type: "spring", stiffness: 260, damping: 26 }}
              className="absolute top-[26px] -translate-x-1/2 rounded-full bg-[#38BDF8] border-2 border-[#F1F5F9] shadow-[0_0_12px_rgba(56,189,248,0.85)] pointer-events-none z-10"
              style={{ width: 18, height: 18 }}
            />

            <div className="flex items-center justify-between mt-3 text-[11px] font-mono tabular-nums">
              <span className="text-[#6EE7B7]">
                Normal &lt;{bandLowPct.toFixed(1)}%
              </span>
              <span className="text-[#FDE68A]">
                Review {bandLowPct.toFixed(1)}–{bandHighPct.toFixed(1)}%
              </span>
              <span className="text-[#FDA4AF]">
                Pneumonia &gt;{bandHighPct.toFixed(1)}%
              </span>
            </div>

            <div className="text-center text-[11px] font-mono text-[#9FB0C7] mt-1 tabular-nums">
              {thresholdDesc}
            </div>
          </div>
        </>
      )}
    </div>
  );
};
