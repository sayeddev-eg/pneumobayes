import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Table } from "lucide-react";
import type { BayesTraceStep } from "../../types/diagnosis";

interface BayesTraceTableProps {
  steps: BayesTraceStep[];
}

const SHORT_NAMES: Record<string, string> = {
  E1: "Fever",
  E2: "Cough",
  E3: "Dyspnea",
  E4: "Hypoxemia",
  E5: "Chest Pain",
};

const isImagePosteriorStep = (step: BayesTraceStep): boolean =>
  step.evidence_id === "E0" || step.evidence_id === "PRIOR" || step.state === "prior";

export const BayesTraceTable: React.FC<BayesTraceTableProps> = ({ steps }) => {
  const [showTable, setShowTable] = useState<boolean>(false);

  const finalStep = steps.length > 0 ? steps[steps.length - 1] : null;
  const initialStep = steps.length > 0 ? steps[0] : null;
  const totalShift =
    finalStep && initialStep
      ? (finalStep.posterior_after - initialStep.posterior_after) * 100
      : 0;

  return (
    <div className="glass-card rounded-2xl p-5 flex flex-col select-none">
      <div className="flex items-center justify-between mb-3 shrink-0">
        <div>
          <h3 className="text-sm font-semibold text-[#F1F5F9]">
            Sequential Update Trace
          </h3>
          <p className="text-[11.5px] text-[#9FB0C7]">
            Step-by-step probability shift from image evidence E0
          </p>
        </div>

        {steps.length > 0 && (
          <button
            type="button"
            onClick={() => setShowTable((v) => !v)}
            className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#303E54] hover:bg-[#3E4F69] border border-[#3E4F69] text-[11px] font-medium text-[#F1F5F9] transition-colors"
          >
            <Table size={12} />
            <span>{showTable ? "Flow View" : "Audit Table"}</span>
          </button>
        )}
      </div>

      {steps.length === 0 ? (
        <div className="text-xs text-[#9FB0C7] py-3">No active trace steps.</div>
      ) : !showTable ? (
        <div className="space-y-3">
          <div className="flex items-center flex-wrap gap-2">
            <AnimatePresence mode="popLayout">
              {steps.map((step, idx) => {
                const isE0 = isImagePosteriorStep(step);
                const shortLabel = isE0
                  ? "CNN P(H|E0)"
                  : `${step.state === "present" ? "+" : "−"} ${
                      SHORT_NAMES[step.evidence_id] ?? step.evidence_id
                    }`;

                return (
                  <motion.div
                    key={`${step.evidence_id}-${step.state}`}
                    layout
                    initial={{ opacity: 0, scale: 0.88, y: 6 }}
                    animate={{ opacity: 1, scale: 1, y: 0 }}
                    exit={{ opacity: 0, scale: 0.88, y: -6 }}
                    transition={{ type: "spring", stiffness: 360, damping: 26 }}
                    className="flex items-center gap-2"
                  >
                    <div
                      className={`px-3 py-2 rounded-xl border font-mono text-xs tabular-nums ${
                        isE0
                          ? "bg-[#1F2A3B] border-[#3E4F69] text-[#F1F5F9]"
                          : step.state === "present"
                          ? "bg-[#1C344D] border-[#38BDF8]/50 text-[#F1F5F9]"
                          : "bg-[#173D36] border-[#34D399]/45 text-[#F1F5F9]"
                      }`}
                    >
                      <div className="font-semibold">
                        {shortLabel}: {(step.posterior_after * 100).toFixed(1)}%
                      </div>
                      {!isE0 && (
                        <div className="text-[10.5px] text-[#CBD5E1]">
                          LR {step.likelihood_ratio.toFixed(2)}×
                        </div>
                      )}
                    </div>

                    {idx < steps.length - 1 && (
                      <ArrowRight size={14} className="text-[#9FB0C7] shrink-0" />
                    )}
                  </motion.div>
                );
              })}
            </AnimatePresence>
          </div>

          {finalStep && (
            <p className="text-xs text-[#CBD5E1] leading-relaxed">
              {steps.length === 1
                ? `Image posterior P(H|E0) is ${(
                    finalStep.posterior_after * 100
                  ).toFixed(
                    1
                  )}%. Toggle symptoms above to compute the normative posterior given the stated likelihoods.`
                : `Active symptoms shifted P(H|E0) by ${
                    totalShift >= 0 ? "+" : ""
                  }${totalShift.toFixed(1)}% to a normative posterior of ${(
                    finalStep.posterior_after * 100
                  ).toFixed(1)}% given the stated likelihoods.`}
            </p>
          )}
        </div>
      ) : (
        <div className="border border-[#3E4F69] rounded-xl overflow-hidden bg-[#1F2A3B]">
          <table className="w-full text-left border-collapse font-mono text-[11px] tabular-nums">
            <thead>
              <tr className="bg-[#263245] text-[#CBD5E1] border-b border-[#3E4F69]">
                <th className="py-2 px-3 font-medium">#</th>
                <th className="py-2 px-3 font-medium">Evidence</th>
                <th className="py-2 px-3 font-medium">State</th>
                <th className="py-2 px-3 font-medium text-right">LR</th>
                <th className="py-2 px-3 font-medium text-right">Posterior</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#3E4F69]/50">
              {steps.map((step) => {
                const isE0 = isImagePosteriorStep(step);
                return (
                  <tr key={step.step_index} className="text-[#F1F5F9]">
                    <td className="py-2 px-3 text-[#9FB0C7]">{step.step_index}</td>
                    <td className="py-2 px-3">
                      <span className="text-[#7DD3FC] mr-1.5">{step.evidence_id}</span>
                      <span className="font-sans text-[#F1F5F9]">
                        {isE0 ? "CNN P(H|E0)" : step.label_en}
                      </span>
                    </td>
                    <td className="py-2 px-3 uppercase text-[#CBD5E1]">
                      {isE0 ? "E0" : step.state}
                    </td>
                    <td className="py-2 px-3 text-right">
                      {step.likelihood_ratio.toFixed(2)}×
                    </td>
                    <td className="py-2 px-3 text-right text-[#7DD3FC] font-semibold">
                      {(step.posterior_after * 100).toFixed(1)}%
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
};
