import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertCircle,
  FlaskConical,
  FolderOpen,
  LayoutGrid,
  X,
} from "lucide-react";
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
    async (prior: number, states: Record<string, EvidenceState>) => {
      try {
        const res = await updateBayesianPosterior(prior, states);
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
            : "Could not connect to FastAPI server on port 8000."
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

  return (
    <div className="h-screen w-screen flex flex-col bg-[#070A0F] text-[#E6EDF3] font-sans overflow-hidden">
      <TopBar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        health={health}
        samples={samples}
        selectedSampleId={selectedSampleId}
        onSelectSample={handleLoadSample}
        onUploadFile={handleUploadFile}
        isLoading={isLoadingScan}
        currentDecisionZone={activeDecisionZone}
      />

      {errorBanner && (
        <div className="px-4 py-1.5 bg-[#181E27] border-b border-[#F85149] flex items-center justify-between text-[12px] font-mono text-[#F85149] shrink-0">
          <div className="flex items-center gap-2">
            <AlertCircle size={14} strokeWidth={1.5} />
            <span>{errorBanner}</span>
          </div>
          <button
            type="button"
            onClick={() => setErrorBanner(null)}
            className="text-[#8B949E] hover:text-[#E6EDF3]"
          >
            <X size={14} strokeWidth={1.5} />
          </button>
        </div>
      )}

      <div className="flex-1 flex min-h-0 overflow-hidden">
        {/* Left Slim Navigation Rail */}
        <aside className="w-16 bg-[#0B0F17] border-r border-[#1E2736] flex flex-col items-center justify-between py-3 shrink-0 select-none">
          <div className="flex flex-col items-center gap-2 w-full px-1.5">
            <button
              type="button"
              onClick={() => setActiveTab("workspace")}
              className={`w-full py-2 rounded flex flex-col items-center gap-1 transition-all border-l-2 ${
                activeTab === "workspace"
                  ? "bg-[#131C2E] border-[#38BDF8] text-[#38BDF8]"
                  : "border-transparent text-[#8B949E] hover:text-[#E6EDF3]"
              }`}
            >
              <LayoutGrid size={17} strokeWidth={1.75} />
              <span className="text-[9px] font-medium leading-tight text-center">
                Workspace
              </span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab("bias_lab")}
              className={`w-full py-2 rounded flex flex-col items-center gap-1 transition-all border-l-2 ${
                activeTab === "bias_lab"
                  ? "bg-[#131C2E] border-[#38BDF8] text-[#38BDF8]"
                  : "border-transparent text-[#8B949E] hover:text-[#E6EDF3]"
              }`}
            >
              <FlaskConical size={17} strokeWidth={1.75} />
              <span className="text-[9px] font-medium leading-tight text-center">
                Bias Lab
              </span>
            </button>

            {samples.length > 0 && (
              <div className="w-full pt-2 mt-1 border-t border-[#1E2736] flex flex-col items-center gap-1.5">
                <FolderOpen size={13} className="text-[#8B949E] mb-0.5" />
                {samples.map((s, idx) => (
                  <button
                    key={s.id}
                    type="button"
                    onClick={() => {
                      setActiveTab("workspace");
                      handleLoadSample(s.id);
                    }}
                    title={s.title}
                    className={`w-full py-1 rounded text-[10px] font-mono transition-colors ${
                      selectedSampleId === s.id
                        ? "bg-[#162238] text-[#38BDF8] border border-[#2563EB]/60 font-semibold"
                        : "text-[#8B949E] hover:text-[#E6EDF3] hover:bg-[#111722]"
                    }`}
                  >
                    C0{idx + 1}
                  </button>
                ))}
              </div>
            )}
          </div>

          <div className="flex flex-col items-center gap-1 text-[#8B949E]">
            <div className="w-7 h-7 rounded-full bg-[#131C2E] border border-[#263244] flex items-center justify-center text-[#38BDF8]">
              <Activity size={13} strokeWidth={1.75} />
            </div>
            <span className="text-[9px] font-mono">CDSS</span>
          </div>
        </aside>

        {/* Main Workspace / Bias Lab Content Area */}
        {activeTab === "workspace" ? (
          <main className="flex-1 flex gap-3.5 p-3.5 w-full min-h-0 overflow-hidden bg-[#070A0F]">
            <div className="w-[54%] h-full min-h-0">
              <XRayViewport
                scan={currentScan}
                isLoading={isLoadingScan}
                onUploadFile={handleUploadFile}
              />
            </div>

            <aside className="w-[46%] h-full min-h-0 flex flex-col bg-[#0E131D] border border-[#1E2736] rounded-md overflow-hidden">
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
            </aside>
          </main>
        ) : (
          <BiasLabView
            catalog={catalog}
            samples={samples}
            currentWorkspaceScan={currentScan}
          />
        )}
      </div>
    </div>
  );
};

export default App;
