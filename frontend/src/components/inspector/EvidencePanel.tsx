import React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  HeartPulse,
  RotateCcw,
  ShieldAlert,
  Thermometer,
  Wind,
  type LucideIcon,
} from "lucide-react";
import type {
  EvidenceCatalogItem,
  EvidenceState,
} from "../../types/diagnosis";

interface EvidencePanelProps {
  catalog: EvidenceCatalogItem[];
  evidenceStates: Record<string, EvidenceState>;
  onChangeState: (evidenceId: string, newState: EvidenceState) => void;
  onResetAll: () => void;
  disabled: boolean;
}

const SYMPTOM_ICONS: Record<string, LucideIcon> = {
  E1: Thermometer,
  E2: Wind,
  E3: Activity,
  E4: HeartPulse,
  E5: ShieldAlert,
};

export const EvidencePanel: React.FC<EvidencePanelProps> = ({
  catalog,
  evidenceStates,
  onChangeState,
  onResetAll,
  disabled,
}) => {
  const activeCount = Object.values(evidenceStates).filter(
    (s) => s === "present" || s === "absent"
  ).length;

  return (
    <div className="glass-card rounded-2xl p-5 shrink-0 select-none">
      <div className="flex items-center justify-between mb-3.5">
        <div>
          <h2 className="text-sm font-semibold text-[#F1F5F9]">
            Clinical Symptoms (E1–E5)
          </h2>
          <p className="text-[11.5px] text-[#9FB0C7] mt-0.5">
            Toggle findings to update the normative posterior sequentially
          </p>
        </div>

        {activeCount > 0 && (
          <motion.button
            type="button"
            initial={{ scale: 0.9, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            whileTap={{ scale: 0.95 }}
            disabled={disabled}
            onClick={onResetAll}
            className="flex items-center gap-1.5 px-3 py-1 rounded-full bg-[#303E54] hover:bg-[#3E4F69] text-[#F1F5F9] border border-[#3E4F69] text-xs font-medium transition-colors"
          >
            <RotateCcw size={12} />
            <span>Reset ({activeCount})</span>
          </motion.button>
        )}
      </div>

      <div className="space-y-2.5">
        {catalog.map((item) => {
          const currentState: EvidenceState = evidenceStates[item.id] ?? "unknown";
          const IconComponent = SYMPTOM_ICONS[item.id] ?? Activity;
          const activeLr =
            currentState === "absent" ? item.absent_lr : item.present_lr;

          return (
            <motion.div
              key={item.id}
              layout
              whileHover={{ y: -1 }}
              transition={{ duration: 0.15 }}
              className={`flex items-center justify-between gap-3 px-3.5 py-2.5 rounded-xl border transition-colors ${
                currentState === "present"
                  ? "bg-[#1C344D] border-[#38BDF8]/55"
                  : currentState === "absent"
                  ? "bg-[#173D36]/80 border-[#34D399]/45"
                  : "bg-[#1F2A3B] border-[#3E4F69]/65 hover:border-[#5B7294]"
              }`}
            >
              <div className="flex items-center gap-3 min-w-0 flex-1">
                <div
                  className={`w-8 h-8 rounded-lg flex items-center justify-center shrink-0 transition-colors ${
                    currentState === "present"
                      ? "bg-[#38BDF8]/20 text-[#7DD3FC]"
                      : currentState === "absent"
                      ? "bg-[#34D399]/20 text-[#6EE7B7]"
                      : "bg-[#263245] text-[#CBD5E1]"
                  }`}
                >
                  <IconComponent size={15} strokeWidth={2} />
                </div>

                <div className="min-w-0 flex-1">
                  <div className="text-[13px] font-medium text-[#F1F5F9] truncate">
                    {item.label_en}
                  </div>
                  <div className="flex items-center gap-2 mt-0.5 text-[11px] font-mono text-[#9FB0C7] tabular-nums">
                    <span
                      className={
                        currentState === "present"
                          ? "text-[#7DD3FC] font-semibold"
                          : currentState === "absent"
                          ? "text-[#6EE7B7] font-semibold"
                          : "text-[#CBD5E1]"
                      }
                    >
                      LR {activeLr.toFixed(2)}×
                    </span>
                    <span className="text-[#3E4F69]">•</span>
                    <span>
                      P(E|H) {item.p_given_pneumonia.toFixed(2)} / P(E|Hᶜ){" "}
                      {item.p_given_normal.toFixed(2)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex items-center bg-[#263245] p-1 rounded-full border border-[#3E4F69] shrink-0 text-[11px] font-medium">
                {(
                  [
                    { state: "unknown", label: "—" },
                    { state: "present", label: "Yes" },
                    { state: "absent", label: "No" },
                  ] as const
                ).map((opt) => {
                  const selected = currentState === opt.state;
                  return (
                    <button
                      key={opt.state}
                      type="button"
                      disabled={disabled}
                      onClick={() => onChangeState(item.id, opt.state)}
                      className={`px-3 py-1 rounded-full transition-all disabled:opacity-40 ${
                        selected
                          ? opt.state === "present"
                            ? "bg-[#38BDF8] text-[#1E2736] font-semibold"
                            : opt.state === "absent"
                            ? "bg-[#34D399] text-[#1E2736] font-semibold"
                            : "bg-[#3E4F69] text-[#F1F5F9]"
                          : "text-[#CBD5E1] hover:text-[#F1F5F9]"
                      }`}
                    >
                      {opt.label}
                    </button>
                  );
                })}
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
};
