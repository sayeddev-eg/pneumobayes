import React from "react";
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
    <div className="bg-[#0E131D] border-b border-[#1E2736] px-5 py-3.5 shrink-0 select-none">
      <div className="flex items-center justify-between mb-2.5">
        <span className="text-[12px] font-semibold text-[#F0F6FC]">
          Sequential Clinical Evidence Board
        </span>

        {activeCount > 0 && (
          <button
            type="button"
            disabled={disabled}
            onClick={onResetAll}
            className="flex items-center gap-1 px-2 py-0.5 rounded bg-[#131B26] hover:border-[#38BDF8]/60 text-[#8B949E] hover:text-[#F0F6FC] border border-[#263244] text-[11px] transition-colors"
          >
            <RotateCcw size={11} strokeWidth={1.5} />
            <span>Reset ({activeCount})</span>
          </button>
        )}
      </div>

      <div className="space-y-1.5">
        {catalog.map((item) => {
          const currentState: EvidenceState = evidenceStates[item.id] ?? "unknown";
          const IconComponent = SYMPTOM_ICONS[item.id] ?? Activity;
          const activeLr =
            currentState === "present"
              ? item.present_lr
              : currentState === "absent"
              ? item.absent_lr
              : item.present_lr;

          return (
            <div
              key={item.id}
              className={`flex items-center justify-between gap-3 px-3 py-2 rounded-md border transition-all ${
                currentState === "present"
                  ? "bg-[#131C2E] border-[#2563EB]/80"
                  : currentState === "absent"
                  ? "bg-[#111923] border-[#238636]/70"
                  : "bg-[#111722] border-[#1E2736]"
              }`}
            >
              <div className="flex items-center gap-2.5 min-w-0 flex-1">
                <div
                  className={`w-7 h-7 rounded flex items-center justify-center shrink-0 border ${
                    currentState === "present"
                      ? "bg-[#162238] border-[#2563EB]/60 text-[#38BDF8]"
                      : currentState === "absent"
                      ? "bg-[#0D2818] border-[#238636]/60 text-[#3FB950]"
                      : "bg-[#0B0F17] border-[#1E2736] text-[#8B949E]"
                  }`}
                >
                  <IconComponent size={14} strokeWidth={1.75} />
                </div>

                <div className="min-w-0 flex-1">
                  <div className="text-[12px] font-medium text-[#F0F6FC] truncate">
                    {item.label_en}
                  </div>
                  <div className="flex items-center gap-2 mt-0.5 text-[10px] font-mono text-[#8B949E] tabular-nums">
                    <span>P(E|H) = {item.p_given_pneumonia.toFixed(2)}</span>
                    <span>•</span>
                    <span>P(E|Hᶜ) = {item.p_given_normal.toFixed(2)}</span>
                    <span>•</span>
                    <span
                      className={
                        currentState === "present"
                          ? "text-[#38BDF8] font-semibold"
                          : currentState === "absent"
                          ? "text-[#3FB950] font-semibold"
                          : "text-[#8B949E]"
                      }
                    >
                      LR: {activeLr.toFixed(2)}
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex items-center bg-[#090D14] p-0.5 rounded border border-[#263244] shrink-0 font-mono text-[10px]">
                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onChangeState(item.id, "unknown")}
                  className={`px-2.5 py-1 rounded font-medium transition-colors ${
                    currentState === "unknown"
                      ? "bg-[#1A2332] text-[#C9D1D9] border border-[#263244]"
                      : "text-[#8B949E] hover:text-[#F0F6FC] border border-transparent"
                  } disabled:opacity-40`}
                >
                  —
                </button>

                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onChangeState(item.id, "present")}
                  className={`px-2.5 py-1 rounded font-semibold transition-colors ${
                    currentState === "present"
                      ? "bg-[#2563EB] text-[#FFFFFF]"
                      : "text-[#C9D1D9] hover:text-[#FFFFFF]"
                  } disabled:opacity-40`}
                >
                  PRESENT
                </button>

                <button
                  type="button"
                  disabled={disabled}
                  onClick={() => onChangeState(item.id, "absent")}
                  className={`px-2.5 py-1 rounded font-semibold transition-colors ${
                    currentState === "absent"
                      ? "bg-[#059669] text-[#FFFFFF]"
                      : "text-[#C9D1D9] hover:text-[#FFFFFF]"
                  } disabled:opacity-40`}
                >
                  ABSENT
                </button>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
