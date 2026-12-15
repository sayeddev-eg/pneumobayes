import React, { useState } from "react";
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
    <div className="bg-[#0E131D] flex-1 flex flex-col min-h-0 px-5 py-3 overflow-y-auto select-none">
      <div className="flex items-center justify-between mb-2.5 shrink-0">
        <span className="text-[12px] font-semibold text-[#F0F6FC]">
          Sequential Bayesian Trace &amp; Audit Trail
        </span>

        {steps.length > 0 && (
          <button
            type="button"
            onClick={() => setShowTable((v) => !v)}
            className="flex items-center gap-1 px-2 py-0.5 rounded bg-[#131B26] border border-[#263244] hover:border-[#38BDF8]/60 text-[10px] font-mono text-[#C9D1D9]"
          >
            <Table size={11} strokeWidth={1.5} />
            <span>{showTable ? "Flow View" : "Table View"}</span>
          </button>
        )}
      </div>

      {steps.length === 0 ? (
        <div className="text-[11px] text-[#8B949E] py-3">
          No active trace steps.
        </div>
      ) : !showTable ? (
        <div className="space-y-2.5">
          {/* Horizontal Connected Step Flow Chain */}
          <div className="flex items-center flex-wrap gap-1.5">
            {steps.map((step, idx) => {
              const isE0 = isImagePosteriorStep(step);
              const shortLabel = isE0
                ? "CNN P(H|E0)"
                : `${step.state === "present" ? "+" : "−"} ${
                    SHORT_NAMES[step.evidence_id] ?? step.evidence_id
                  }`;

              return (
                <React.Fragment key={`${step.step_index}-${step.evidence_id}`}>
                  <div
                    className={`px-2.5 py-1.5 rounded border font-mono text-[11px] tabular-nums ${
                      isE0
                        ? "bg-[#111722] border-[#263244] text-[#E6EDF3]"
                        : step.state === "present"
                        ? "bg-[#131C2E] border-[#2563EB]/70 text-[#F0F6FC]"
                        : "bg-[#0D2818]/60 border-[#238636]/70 text-[#F0F6FC]"
                    }`}
                  >
                    <div className="font-semibold">
                      {shortLabel}: {(step.posterior_after * 100).toFixed(1)}%
                    </div>
                    {!isE0 && (
                      <div className="text-[9px] text-[#8B949E]">
                        LR: {step.likelihood_ratio.toFixed(2)}
                      </div>
                    )}
                  </div>

                  {idx < steps.length - 1 && (
                    <ArrowRight
                      size={13}
                      strokeWidth={1.75}
                      className="text-[#8B949E] shrink-0"
                    />
                  )}
                </React.Fragment>
              );
            })}

            {steps.length > 1 && finalStep && (
              <>
                <ArrowRight
                  size={13}
                  strokeWidth={1.75}
                  className="text-[#38BDF8] shrink-0"
                />
                <div className="px-2.5 py-1.5 rounded border bg-[#162238] border-[#38BDF8] font-mono text-[11px] font-semibold text-[#F0F6FC] tabular-nums">
                  Posterior: {(finalStep.posterior_after * 100).toFixed(1)}%
                </div>
              </>
            )}
          </div>

          {finalStep && (
            <div className="text-[11px] text-[#8B949E] leading-relaxed pt-1">
              <strong className="text-[#C9D1D9]">Summary:</strong>{" "}
              {steps.length === 1
                ? `Image posterior P(H|E0) is ${(
                    finalStep.posterior_after * 100
                  ).toFixed(
                    1
                  )}%. Toggle clinical findings above to compute the normative posterior given the stated likelihoods.`
                : `Symptom evidence shifted P(H|E0) by ${
                    totalShift >= 0 ? "+" : ""
                  }${totalShift.toFixed(
                    1
                  )}% to a normative posterior of ${(
                    finalStep.posterior_after * 100
                  ).toFixed(1)}% given the stated likelihoods.`}
            </div>
          )}
        </div>
      ) : (
        <div className="border border-[#1E2736] rounded overflow-hidden bg-[#090D14]">
          <table className="w-full text-left border-collapse font-mono text-[10px] tabular-nums">
            <thead>
              <tr className="bg-[#131B26] text-[#8B949E] border-b border-[#1E2736]">
                <th className="py-1 px-2 font-medium">#</th>
                <th className="py-1 px-2 font-medium">Evidence</th>
                <th className="py-1 px-2 font-medium">State</th>
                <th className="py-1 px-2 font-medium text-right">P(E|H)</th>
                <th className="py-1 px-2 font-medium text-right">P(E|Hᶜ)</th>
                <th className="py-1 px-2 font-medium text-right">LR</th>
                <th className="py-1 px-2 font-medium text-right">Posterior</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1E2736]">
              {steps.map((step) => {
                const isE0 = isImagePosteriorStep(step);
                return (
                  <tr key={step.step_index} className="text-[#E6EDF3]">
                    <td className="py-1 px-2 text-[#8B949E]">{step.step_index}</td>
                    <td className="py-1 px-2">
                      <span className="text-[#38BDF8] mr-1">{step.evidence_id}</span>
                      <span className="font-sans text-[#C9D1D9]">
                        {isE0 ? "CNN P(H|E0)" : step.label_en}
                      </span>
                    </td>
                    <td className="py-1 px-2 uppercase text-[#8B949E]">
                      {isE0 ? "E0" : step.state}
                    </td>
                    <td className="py-1 px-2 text-right text-[#8B949E]">
                      {isE0 ? "—" : step.p_e_given_h.toFixed(2)}
                    </td>
                    <td className="py-1 px-2 text-right text-[#8B949E]">
                      {isE0 ? "—" : step.p_e_given_hc.toFixed(2)}
                    </td>
                    <td className="py-1 px-2 text-right">
                      {step.likelihood_ratio.toFixed(2)}×
                    </td>
                    <td className="py-1 px-2 text-right text-[#38BDF8] font-semibold">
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
