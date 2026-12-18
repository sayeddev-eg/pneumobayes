import React, { useCallback, useEffect, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { AlertCircle, X } from "lucide-react";
import {
  analyzeSampleById,
  analyzeUploadedFile,
  fetchHealth,
  fetchSamples,
  updateBayesianPosterior,
} from "./api/client";
import { BayesTraceTable } from "./components/inspector/BayesTraceTable";
import { DecisionGauge } from "./components/inspector/DecisionGauge";
import { EvidencePanel } from "./components/inspector/EvidencePanel";
import { BiasLabView } from "./components/lab/BiasLabView";
import { TopBar } from "./components/layout/TopBar";
import { XRayViewport } from "./components/viewport/XRayViewport";
import type {
  AnalyzeResponse,
  BayesUpdateResponse,
  EvidenceCatalogItem,
  EvidenceState,
  HealthResponse,
  SampleScanItem,
  WorkspaceTab,
} from "./types/diagnosis";

const FALLBACK_CATALOG: EvidenceCatalogItem[] = [
  {
    id: "E1",
    label_en: "High Fever (> 38.5°C)",
    label_ar: "ارتفاع الحرارة (> 38.5°C)",
    p_given_pneumonia: 0.82,
    p_given_normal: 0.15,
    present_lr: 5.4667,
    absent_lr: 0.2118,
  },
  {
    id: "E2",
    label_en: "Productive Cough (Sputum)",
    label_ar: "كحة مصحوبة ببلغم",
    p_given_pneumonia: 0.78,
    p_given_normal: 0.2,
    present_lr: 3.9,
    absent_lr: 0.275,
  },
  {
    id: "E3",
    label_en: "Dyspnea / Tachypnea",
    label_ar: "ضيق أو سرعة بالتنفس",
    p_given_pneumonia: 0.72,
    p_given_normal: 0.12,
    present_lr: 6.0,
    absent_lr: 0.3182,
  },
  {
    id: "E4",
    label_en: "Hypoxemia (SpO2 < 94%)",
    label_ar: "انخفاض تشبع الأكسجين (SpO2 < 94%)",
    p_given_pneumonia: 0.68,
    p_given_normal: 0.06,
    present_lr: 11.3333,
    absent_lr: 0.3404,
  },
  {
    id: "E5",
    label_en: "Pleuritic Chest Pain",
    label_ar: "ألم بالصدر مع التنفس",
    p_given_pneumonia: 0.55,
    p_given_normal: 0.14,
    present_lr: 3.9286,
    absent_lr: 0.5233,
  },
];

const INITIAL_EVIDENCE_STATES: Record<string, EvidenceState> = {
  E1: "unknown",
  E2: "unknown",
  E3: "unknown",
  E4: "unknown",
  E5: "unknown",
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("workspace");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [samples, setSamples] = useState<SampleScanItem[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>("");
  const [currentScan, setCurrentScan] = useState<AnalyzeResponse | null>(null);
  const [evidenceStates, setEvidenceStates] = useState<Record<string, EvidenceState>>(
    INITIAL_EVIDENCE_STATES
  );
  const [bayesResult, setBayesResult] = useState<BayesUpdateResponse | null>(null);
  const [isLoadingScan, setIsLoadingScan] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const runBayesUpdate = useCallback(
    async (pE0: number, states: Record<string, EvidenceState>) => {
      try {
        const res = await updateBayesianPosterior(pE0, states);
        setBayesResult(res);
      } catch (err) {
        setErrorBanner(
          err instanceof Error ? err.message : "Bayesian update request failed."
        );
      }
    },
    []
  );

  const handleLoadSample = useCallback(
    async (sampleId: string) => {
      setIsLoadingScan(true);
      setErrorBanner(null);
      setSelectedSampleId(sampleId);
      try {
        const scanRes = await analyzeSampleById(sampleId);
        setCurrentScan(scanRes);
        setHealth((prev) =>
          prev
            ? {
                ...prev,
                is_trained_weights: scanRes.is_trained_weights,
                temperature: scanRes.temperature,
              }
            : prev
        );
        const resetStates = { ...INITIAL_EVIDENCE_STATES };
        setEvidenceStates(resetStates);
        await runBayesUpdate(
          scanRes.p_h_given_e0 ?? scanRes.calibrated_prior,
          resetStates
        );
      } catch (err) {
        setErrorBanner(
          err instanceof Error ? err.message : "Failed to analyze sample scan."
        );
      } finally {
        setIsLoadingScan(false);
      }
    },
    [runBayesUpdate]
  );

  const handleUploadFile = useCallback(
    async (file: File) => {
      setIsLoadingScan(true);
      setErrorBanner(null);
      setSelectedSampleId("");
      setActiveTab("workspace");
      try {
        const scanRes = await analyzeUploadedFile(file);
        setCurrentScan(scanRes);
        setHealth((prev) =>
          prev
            ? {
                ...prev,
                is_trained_weights: scanRes.is_trained_weights,
                temperature: scanRes.temperature,
              }
            : prev
        );
        const resetStates = { ...INITIAL_EVIDENCE_STATES };
        setEvidenceStates(resetStates);
        await runBayesUpdate(
          scanRes.p_h_given_e0 ?? scanRes.calibrated_prior,
          resetStates
        );
      } catch (err) {
        setErrorBanner(
          err instanceof Error ? err.message : "Failed to analyze uploaded image."
        );
      } finally {
        setIsLoadingScan(false);
      }
    },
    [runBayesUpdate]
  );

  useEffect(() => {
    let mounted = true;
    async function bootstrap() {
      try {
        const [healthRes, samplesRes] = await Promise.all([
          fetchHealth(),
          fetchSamples(),
        ]);
        if (!mounted) return;
        setHealth(healthRes);
        setSamples(samplesRes.samples);
        if (samplesRes.samples.length > 0) {
          await handleLoadSample(samplesRes.samples[0].id);
        }
      } catch (err) {
        if (!mounted) return;
        setErrorBanner(
          err instanceof Error
            ? `Backend connection warning: ${err.message}`
            : "Could not connect to FastAPI server."
        );
      }
    }
    bootstrap();
    return () => {
      mounted = false;
    };
  }, [handleLoadSample]);

  const handleEvidenceChange = async (
    evidenceId: string,
    newState: EvidenceState
  ) => {
    if (!currentScan) return;
    const nextStates: Record<string, EvidenceState> = {
      ...evidenceStates,
      [evidenceId]: newState,
    };
    setEvidenceStates(nextStates);
    await runBayesUpdate(
      currentScan.p_h_given_e0 ?? currentScan.calibrated_prior,
      nextStates
    );
  };

  const handleResetEvidence = async () => {
    if (!currentScan) return;
    const resetStates = { ...INITIAL_EVIDENCE_STATES };
    setEvidenceStates(resetStates);
    await runBayesUpdate(
      currentScan.p_h_given_e0 ?? currentScan.calibrated_prior,
      resetStates
    );
  };

  const catalog = health?.evidence_catalog ?? FALLBACK_CATALOG;
  const activeDecisionZone =
    bayesResult?.decision_zone ?? currentScan?.initial_decision ?? null;

  // Soft harmonious ambient radial tint aligned with live diagnosis zone
  const auraColor =
    activeDecisionZone === "PNEUMONIA"
      ? "rgba(251, 113, 133, 0.14)"
      : activeDecisionZone === "UNCERTAIN"
      ? "rgba(251, 191, 36, 0.12)"
      : activeDecisionZone === "NORMAL"
      ? "rgba(52, 211, 153, 0.12)"
      : "rgba(56, 189, 248, 0.12)";

  return (
    <div className="relative min-h-screen w-full flex flex-col bg-[#1E2736] text-[#F1F5F9] font-sans overflow-x-clip">
      {/* Subtle Ambient Aura */}
      <div
        className="pointer-events-none fixed inset-0 transition-all duration-700"
        style={{
          background: `radial-gradient(58% 42% at 22% 8%, ${auraColor} 0%, transparent 70%), radial-gradient(45% 38% at 86% 12%, rgba(56, 189, 248, 0.11) 0%, transparent 70%)`,
        }}
      />

      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        onUploadFile={handleUploadFile}
        isLoading={isLoadingScan}
      />

      <AnimatePresence>
        {errorBanner && (
          <motion.div
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            className="max-w-[1560px] w-full mx-auto px-4 sm:px-6 pt-1 z-20"
          >
            <div className="px-4 py-2.5 rounded-xl bg-[#432431] border border-[#FB7185]/45 flex items-center justify-between text-xs font-mono text-[#FDA4AF]">
              <div className="flex items-center gap-2">
                <AlertCircle size={15} />
                <span>{errorBanner}</span>
              </div>
              <button
                type="button"
                onClick={() => setErrorBanner(null)}
                className="text-[#FDA4AF]/80 hover:text-white"
              >
                <X size={15} />
              </button>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <div className="relative z-10 flex-1">
        <AnimatePresence mode="wait">
          {activeTab === "workspace" ? (
            <motion.main
              key="workspace"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22 }}
              className="max-w-[1560px] w-full mx-auto px-4 sm:px-6 pt-2 pb-12 space-y-4"
            >
              {/* Clean Horizontal Sample Case Selector */}
              {samples.length > 0 && (
                <div className="flex items-center gap-2.5 overflow-x-auto pb-1">
                  <span className="text-xs font-medium text-[#9FB0C7] shrink-0 mr-1">
                    Sample Cases:
                  </span>
                  {samples.map((s) => {
                    const active = selectedSampleId === s.id;
                    const pE0 = s.p_h_given_e0 ?? s.calibrated_prior;
                    return (
                      <motion.button
                        key={s.id}
                        type="button"
                        whileHover={{ y: -1 }}
                        whileTap={{ scale: 0.98 }}
                        disabled={isLoadingScan}
                        onClick={() => handleLoadSample(s.id)}
                        className={`flex items-center gap-2.5 px-3.5 py-2 rounded-full border text-xs font-medium shrink-0 transition-all disabled:opacity-50 ${
                          active
                            ? "bg-[#38BDF8] text-[#1E2736] border-[#7DD3FC] font-semibold shadow-md shadow-[#38BDF8]/20"
                            : "bg-[#263245] text-[#CBD5E1] border-[#3E4F69] hover:bg-[#303E54] hover:text-[#F1F5F9]"
                        }`}
                      >
                        <span>{s.title}</span>
                        {typeof pE0 === "number" && (
                          <span
                            className={`px-2 py-0.5 rounded-full text-[10px] font-mono tabular-nums ${
                              active
                                ? "bg-[#1E2736]/20 text-[#1E2736]"
                                : "bg-[#1F2A3B] text-[#9FB0C7]"
                            }`}
                          >
                            {(pE0 * 100).toFixed(0)}%
                          </span>
                        )}
                      </motion.button>
                    );
                  })}
                </div>
              )}

              {/* Spacious 2-Column Interactive Studio */}
              <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
                <div className="lg:col-span-6 lg:sticky lg:top-24">
                  <XRayViewport
                    scan={currentScan}
                    isLoading={isLoadingScan}
                    onUploadFile={handleUploadFile}
                  />
                </div>

                <div className="lg:col-span-6 flex flex-col gap-4">
                  <DecisionGauge
                    imagePosterior={
                      currentScan?.p_h_given_e0 ?? currentScan?.calibrated_prior ?? null
                    }
                    posterior={
                      bayesResult?.posterior ??
                      currentScan?.p_h_given_e0 ??
                      currentScan?.calibrated_prior ??
                      null
                    }
                    decisionZone={activeDecisionZone}
                    decisionLabel={
                      bayesResult?.decision_label ?? currentScan?.decision_label ?? null
                    }
                    decisionBoundary={health?.decision_boundary}
                    uncertaintyBand={health?.uncertainty_band}
                    decisionMode={health?.decision_mode}
                    lossCosts={health?.loss_costs}
                    disclaimer={currentScan?.disclaimer ?? health?.disclaimer}
                    latencyMs={bayesResult?.latency_ms}
                  />

                  <EvidencePanel
                    catalog={catalog}
                    evidenceStates={evidenceStates}
                    onChangeState={handleEvidenceChange}
                    onResetAll={handleResetEvidence}
                    disabled={!currentScan || isLoadingScan}
                  />

                  <BayesTraceTable steps={bayesResult?.step_trace ?? []} />
                </div>
              </div>
            </motion.main>
          ) : (
            <motion.div
              key="bias_lab"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22 }}
            >
              <BiasLabView
                catalog={catalog}
                samples={samples}
                currentWorkspaceScan={currentScan}
              />
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </div>
  );
};

export default App;
