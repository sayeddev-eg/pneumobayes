import React, { useRef } from "react";
import {
  Activity,
  AlertTriangle,
  FolderOpen,
  Scale,
  Upload,
} from "lucide-react";
import type {
  DecisionZone,
  HealthResponse,
  SampleScanItem,
  WorkspaceTab,
} from "../../types/diagnosis";

interface TopBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  health: HealthResponse | null;
  samples: SampleScanItem[];
  selectedSampleId: string;
  onSelectSample: (sampleId: string) => void;
  onUploadFile: (file: File) => void;
  isLoading: boolean;
  currentDecisionZone?: DecisionZone | null;
}

const DEFAULT_DISCLAIMER = "Research prototype. Not for clinical use.";

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  health,
  samples,
  selectedSampleId,
  onSelectSample,
  onUploadFile,
  isLoading,
  currentDecisionZone,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (file) {
      onUploadFile(file);
      e.target.value = "";
    }
  };

  const disclaimerText = health?.disclaimer ?? DEFAULT_DISCLAIMER;

  return (
    <header className="w-full bg-[#0B0F17] border-b border-[#1E2736] select-none shrink-0">
      <div className="h-14 px-5 flex items-center justify-between gap-3">
        <div className="flex items-center gap-4 min-w-0">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="w-8 h-8 rounded-md bg-[#131C2E] border border-[#2563EB]/40 flex items-center justify-center shrink-0">
              <Activity size={17} strokeWidth={2} className="text-[#38BDF8]" />
            </div>
            <div className="min-w-0">
              <div className="flex items-center gap-2 flex-wrap">
                <span className="text-[15px] font-bold tracking-wide text-[#F0F6FC]">
                  PNEUMOBAYES
                </span>
                {health ? (
                  health.is_trained_weights ? (
                    <span className="px-2 py-0.5 rounded text-[10px] font-mono font-medium bg-[#0D2818] text-[#3FB950] border border-[#238636]/60 tabular-nums">
                      {health.model_name} • P(H|E0) Calibrated (T=
                      {health.temperature.toFixed(2)})
                    </span>
                  ) : (
                    <span className="flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-mono bg-[#321418] text-[#F85149] border border-[#F85149]/50">
                      <AlertTriangle size={11} strokeWidth={1.5} />
                      <span>{health.model_name} • Weights Missing (503)</span>
                    </span>
                  )
                ) : null}
              </div>
              <div className="text-[11px] font-mono text-[#D29922] font-medium">
                {disclaimerText}
              </div>
            </div>
          </div>
        </div>

        <nav className="flex items-center gap-1 bg-[#070A0F] p-1 rounded-md border border-[#1E2736] shrink-0">
          <button
            type="button"
            onClick={() => onTabChange("workspace")}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded text-[12px] font-medium transition-all ${
              activeTab === "workspace"
                ? "bg-[#162238] text-[#F0F6FC] border border-[#2563EB]/70"
                : "text-[#8B949E] hover:text-[#F0F6FC] border border-transparent"
            }`}
          >
            <Activity size={14} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Diagnostic Workspace</span>
          </button>

          <button
            type="button"
            onClick={() => onTabChange("bias_lab")}
            className={`flex items-center gap-2 px-3.5 py-1.5 rounded text-[12px] font-medium transition-all ${
              activeTab === "bias_lab"
                ? "bg-[#162238] text-[#F0F6FC] border border-[#2563EB]/70"
                : "text-[#8B949E] hover:text-[#F0F6FC] border border-transparent"
            }`}
          >
            <Scale size={14} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Bayesian Bias Lab</span>
          </button>
        </nav>

        <div className="flex items-center gap-2.5 shrink-0">
          {currentDecisionZone && (
            <div
              className={`hidden xl:flex items-center gap-1.5 px-2.5 py-1 rounded text-[11px] font-mono font-semibold border ${
                currentDecisionZone === "PNEUMONIA"
                  ? "bg-[#321418] text-[#F85149] border-[#F85149]/50"
                  : currentDecisionZone === "UNCERTAIN"
                  ? "bg-[#2D210F] text-[#D29922] border-[#D29922]/50"
                  : "bg-[#0D2818] text-[#3FB950] border-[#238636]/60"
              }`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-current" />
              <span>
                {currentDecisionZone === "PNEUMONIA"
                  ? "PNEUMONIA DETECTED"
                  : currentDecisionZone === "UNCERTAIN"
                  ? "UNCERTAIN • REVIEW REQUIRED"
                  : "NORMAL SCAN"}
              </span>
            </div>
          )}

          <div className="relative flex items-center">
            <FolderOpen
              size={13}
              strokeWidth={1.5}
              className="text-[#8B949E] absolute left-2.5 pointer-events-none"
            />
            <select
              aria-label="Select reference case"
              value={selectedSampleId}
              disabled={isLoading || samples.length === 0}
              onChange={(e) => {
                if (e.target.value) {
                  onSelectSample(e.target.value);
                }
              }}
              className="bg-[#131B26] text-[#E6EDF3] border border-[#263244] hover:border-[#38BDF8]/60 rounded pl-8 pr-6 py-1.5 text-[12px] font-medium focus:outline-none focus:border-[#2563EB] disabled:opacity-50 cursor-pointer"
            >
              <option value="">
                {samples.length > 0 ? "Switch Case..." : "No Cases"}
              </option>
              {samples.map((s) => {
                const pE0 = s.p_h_given_e0 ?? s.calibrated_prior;
                return (
                  <option key={s.id} value={s.id}>
                    {s.title}
                    {typeof pE0 === "number"
                      ? ` (P(H|E0) ${(pE0 * 100).toFixed(0)}%)`
                      : ""}
                  </option>
                );
              })}
            </select>
          </div>

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleFileChange}
            className="hidden"
          />

          <button
            type="button"
            disabled={isLoading}
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded bg-[#162238] hover:bg-[#1E2F4D] text-[#F0F6FC] text-[12px] font-medium border border-[#2563EB]/80 disabled:opacity-50 transition-colors"
          >
            <Upload size={13} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Upload Scan</span>
          </button>
        </div>
      </div>
    </header>
  );
};
