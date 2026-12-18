import React, { useRef } from "react";
import { motion } from "framer-motion";
import {
  Activity,
  AlertTriangle,
  FlaskConical,
  Sparkles,
  Upload,
} from "lucide-react";
import type { HealthResponse, WorkspaceTab } from "../../types/diagnosis";

interface TopBarProps {
  activeTab: WorkspaceTab;
  onTabChange: (tab: WorkspaceTab) => void;
  health: HealthResponse | null;
  onUploadFile: (file: File) => void;
  isLoading: boolean;
}

const DEFAULT_DISCLAIMER = "Research prototype. Not for clinical use.";

export const TopBar: React.FC<TopBarProps> = ({
  activeTab,
  onTabChange,
  health,
  onUploadFile,
  isLoading,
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

  const tabs: { id: WorkspaceTab; label: string; icon: React.ReactNode }[] = [
    {
      id: "workspace",
      label: "Diagnosis Studio",
      icon: <Sparkles size={14} strokeWidth={2} />,
    },
    {
      id: "bias_lab",
      label: "Bias Lab",
      icon: <FlaskConical size={14} strokeWidth={2} />,
    },
  ];

  return (
    <header className="sticky top-0 z-30 w-full px-4 sm:px-6 pt-3 pb-2 shrink-0 select-none">
      <div className="max-w-[1560px] mx-auto glass-card rounded-2xl px-4 sm:px-5 py-2.5 flex items-center justify-between gap-3 flex-wrap">
        {/* Brand + Visible AAA Disclaimer */}
        <div className="flex items-center gap-3 min-w-0">
          <div className="relative w-9 h-9 rounded-xl bg-[#1F2A3B] border border-[#38BDF8]/40 flex items-center justify-center shrink-0">
            <Activity size={18} strokeWidth={2.2} className="text-[#38BDF8]" />
            <span className="absolute -top-0.5 -right-0.5 w-2.5 h-2.5 rounded-full bg-[#34D399] ring-2 ring-[#263245]" />
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            <span className="text-[15px] font-semibold tracking-tight text-[#F1F5F9]">
              PneumoBayes
            </span>
            <span className="px-2.5 py-0.5 rounded-full text-[11px] font-medium bg-[#3D3520] text-[#FDE68A] border border-[#FBBF24]/35">
              {disclaimerText}
            </span>
          </div>
        </div>

        {/* Animated Sliding Tab Pill */}
        <nav className="relative flex items-center gap-1 p-1 rounded-full bg-[#1F2A3B] border border-[#3E4F69]">
          {tabs.map((tab) => {
            const isActive = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => onTabChange(tab.id)}
                className={`relative z-10 flex items-center gap-2 px-4 py-1.5 rounded-full text-[13px] font-medium transition-colors ${
                  isActive
                    ? "text-[#1E2736] font-semibold"
                    : "text-[#CBD5E1] hover:text-[#F1F5F9]"
                }`}
              >
                {isActive && (
                  <motion.span
                    layoutId="activeTabPill"
                    transition={{ type: "spring", stiffness: 420, damping: 32 }}
                    className="absolute inset-0 rounded-full bg-[#38BDF8] shadow-md shadow-[#38BDF8]/25 -z-10"
                  />
                )}
                {tab.icon}
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>

        {/* Model Status Pill + Upload Button */}
        <div className="flex items-center gap-2.5">
          {health && (
            <div
              className={`hidden lg:flex items-center gap-2 px-3 py-1.5 rounded-full text-[11px] font-mono border tabular-nums ${
                health.is_trained_weights
                  ? "bg-[#173D36] text-[#6EE7B7] border-[#34D399]/35"
                  : "bg-[#432431] text-[#FDA4AF] border-[#FB7185]/45"
              }`}
            >
              {health.is_trained_weights ? (
                <>
                  <span className="w-1.5 h-1.5 rounded-full bg-[#34D399]" />
                  <span>
                    {health.model_name} • T={health.temperature.toFixed(2)}
                  </span>
                </>
              ) : (
                <>
                  <AlertTriangle size={12} />
                  <span>Weights Missing (503)</span>
                </>
              )}
            </div>
          )}

          <input
            ref={fileInputRef}
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={handleFileChange}
            className="hidden"
          />

          <motion.button
            type="button"
            whileHover={{ scale: 1.03 }}
            whileTap={{ scale: 0.97 }}
            disabled={isLoading}
            onClick={() => fileInputRef.current?.click()}
            className="flex items-center gap-2 px-4 py-2 rounded-full bg-[#F1F5F9] hover:bg-white text-[#1E2736] text-[12.5px] font-semibold shadow-sm disabled:opacity-50 transition-colors"
          >
            <Upload size={14} strokeWidth={2.2} />
            <span>Upload X-Ray</span>
          </motion.button>
        </div>
      </div>
    </header>
  );
};
