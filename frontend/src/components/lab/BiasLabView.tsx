import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
  AlertTriangle,
  CheckCircle2,
  FileSpreadsheet,
  MinusCircle,
  RefreshCw,
  Upload,
  X,
} from "lucide-react";
import { analyzeSampleById, evaluateCognitiveBias } from "../../api/client";
import type {
  AnalyzeResponse,
  BiasEvaluateResponse,
  EvidenceCatalogItem,
  EvidenceState,
  SampleScanItem,
} from "../../types/diagnosis";

interface BiasLabViewProps {
  catalog: EvidenceCatalogItem[];
  samples: SampleScanItem[];
  currentWorkspaceScan: AnalyzeResponse | null;
}

interface ClinicalScenario {
  id: string;
  shortTitle: string;
  caseLabel: string;
  complaint: string;
  objectiveFindings: string;
  defaultImagePosterior: number;
  preferredSampleIndex: number;
  presetHumanPct: number;
  evidenceStates: Record<string, EvidenceState>;
}

interface CsvResponseRow {
  participantId: string;
  scenarioId?: string;
  estimatePct: number;
}

// Default human estimates (75%, 68%, 72%) are illustrative presets only, not collected data.
const CLINICAL_SCENARIOS: ClinicalScenario[] = [
  {
    id: "scenario_conservatism",
    shortTitle: "Scenario 1 • Borderline",
    caseLabel: "Borderline Scan + Fever & Productive Cough",
    complaint: "Acute fever, productive cough, and mild respiratory discomfort for 3 days.",
    objectiveFindings: "Temp 38.9°C • SpO2 95% • Productive sputum",
    defaultImagePosterior: 0.48,
    preferredSampleIndex: 1,
    presetHumanPct: 75,
    evidenceStates: {
      E1: "present",
      E2: "present",
      E3: "unknown",
      E4: "unknown",
      E5: "unknown",
    },
  },
  {
    id: "scenario_base_rate",
    shortTitle: "Scenario 2 • Low Base Rate",
    caseLabel: "Low Image Posterior + Isolated Fever",
    complaint: "Recent onset of fever and cough with minimal radiographic opacity.",
    objectiveFindings: "Temp 38.6°C • SpO2 97% • Clear auscultation",
    defaultImagePosterior: 0.12,
    preferredSampleIndex: 0,
    presetHumanPct: 68,
    evidenceStates: {
      E1: "present",
      E2: "present",
      E3: "unknown",
      E4: "absent",
      E5: "unknown",
    },
  },
  {
    id: "scenario_hypoxemia",
    shortTitle: "Scenario 3 • Hypoxemia",
    caseLabel: "Ambiguous Scan + Dyspnea & Hypoxemia",
    complaint: "Progressive shortness of breath and pleuritic chest pain.",
    objectiveFindings: "Temp 37.4°C • SpO2 91% • Tachypnea 26/min",
    defaultImagePosterior: 0.54,
    preferredSampleIndex: 3,
    presetHumanPct: 72,
    evidenceStates: {
      E1: "unknown",
      E2: "unknown",
      E3: "present",
      E4: "present",
      E5: "present",
    },
  },
];

function parseNumericEstimatePct(raw: string): number | null {
  const cleaned = raw.trim().replace(/%$/, "");
  if (!cleaned) return null;
  const num = Number(cleaned);
  if (!Number.isFinite(num) || num < 0) return null;
  if (!raw.trim().endsWith("%") && num <= 1.0) {
    return Math.max(0, Math.min(100, num * 100));
  }
  if (num <= 100.0) return num;
  return null;
}

function parseResponsesCsv(csvText: string): CsvResponseRow[] {
  const lines = csvText
    .split(/\r?\n/)
    .map((line) => line.trim())
    .filter((line) => line.length > 0);
  if (lines.length === 0) return [];

  const firstCols = lines[0].split(",").map((c) => c.trim().toLowerCase());
  const estimateHeaders = [
    "estimate_pct",
    "human_probability",
    "human_estimate",
    "estimate",
    "probability",
    "response",
  ];
  const scenarioHeaders = ["scenario_id", "scenario", "case_id", "case"];
  const participantHeaders = ["participant_id", "participant", "clinician_id", "id"];

  let estimateCol = firstCols.findIndex((h) => estimateHeaders.includes(h));
  const scenarioCol = firstCols.findIndex((h) => scenarioHeaders.includes(h));
  const participantCol = firstCols.findIndex((h) => participantHeaders.includes(h));

  const hasHeader =
    estimateCol !== -1 ||
    scenarioCol !== -1 ||
    participantCol !== -1 ||
    firstCols.some((c) => Number.isNaN(Number(c.replace(/%$/, ""))));

  if (estimateCol === -1) estimateCol = 0;

  const startIdx = hasHeader ? 1 : 0;
  const rows: CsvResponseRow[] = [];

  for (let i = startIdx; i < lines.length; i++) {
    const cols = lines[i].split(",").map((c) => c.trim());
    if (cols.length <= estimateCol) continue;
    const pct = parseNumericEstimatePct(cols[estimateCol]);
    if (pct === null) continue;
    rows.push({
      participantId:
        participantCol !== -1 && cols[participantCol]
          ? cols[participantCol]
          : `R${rows.length + 1}`,
      scenarioId:
        scenarioCol !== -1 && cols[scenarioCol] ? cols[scenarioCol] : undefined,
      estimatePct: pct,
    });
  }
  return rows;
}

export const BiasLabView: React.FC<BiasLabViewProps> = ({
  catalog,
  samples,
  currentWorkspaceScan,
}) => {
  const csvInputRef = useRef<HTMLInputElement | null>(null);
  const [scenarioIdx, setScenarioIdx] = useState<number>(0);
  const [labScan, setLabScan] = useState<AnalyzeResponse | null>(currentWorkspaceScan);
  const [loadingScan, setLoadingScan] = useState<boolean>(false);
  const [humanEstimatePct, setHumanEstimatePct] = useState<number>(
    CLINICAL_SCENARIOS[0].presetHumanPct
  );
  const [evaluation, setEvaluation] = useState<BiasEvaluateResponse | null>(null);
  const [evaluating, setEvaluating] = useState<boolean>(false);
  const [csvFilename, setCsvFilename] = useState<string | null>(null);
  const [csvRows, setCsvRows] = useState<CsvResponseRow[]>([]);
  const [csvError, setCsvError] = useState<string | null>(null);

  const activeScenario = CLINICAL_SCENARIOS[scenarioIdx] ?? CLINICAL_SCENARIOS[0];
  const effectiveImageP =
    labScan?.p_h_given_e0 ??
    labScan?.calibrated_prior ??
    activeScenario.defaultImagePosterior;

  const activeCsvRows = useMemo(() => {
    if (csvRows.length === 0) return [];
    const matched = csvRows.filter((r) => {
      if (!r.scenarioId) return false;
      const norm = r.scenarioId.toLowerCase();
      return (
        norm === activeScenario.id.toLowerCase() ||
        norm === String(scenarioIdx + 1) ||
        norm === `case_0${scenarioIdx + 1}` ||
        norm === `case_${scenarioIdx + 1}`
      );
    });
    return matched.length > 0 ? matched : csvRows;
  }, [csvRows, activeScenario.id, scenarioIdx]);

  const csvStats = useMemo(() => {
    if (activeCsvRows.length === 0) return null;
    const vals = activeCsvRows.map((r) => r.estimatePct).sort((a, b) => a - b);
    const n = vals.length;
    const mean = vals.reduce((acc, v) => acc + v, 0) / n;
    const mid = Math.floor(n / 2);
    const median = n % 2 === 0 ? (vals[mid - 1] + vals[mid]) / 2 : vals[mid];
    const variance = vals.reduce((acc, v) => acc + (v - mean) ** 2, 0) / n;
    const sd = Math.sqrt(variance);
    return { n, mean, median, sd, vals };
  }, [activeCsvRows]);

  const jointLr = useMemo(() => {
    let prod = 1.0;
    for (const ev of catalog) {
      const st = activeScenario.evidenceStates[ev.id] ?? "unknown";
      if (st === "present") prod *= ev.present_lr;
      else if (st === "absent") prod *= ev.absent_lr;
    }
    return prod;
  }, [catalog, activeScenario]);

  const runEvaluation = async (pE0Val: number, humanPctVal: number) => {
    setEvaluating(true);
    try {
      const res = await evaluateCognitiveBias(
        pE0Val,
        activeScenario.evidenceStates,
        humanPctVal / 100
      );
      setEvaluation(res);
    } catch {
      // ignore transient error
    } finally {
      setEvaluating(false);
    }
  };

  useEffect(() => {
    const initialEstimate = csvStats
      ? Math.round(csvStats.mean * 10) / 10
      : activeScenario.presetHumanPct;
    setHumanEstimatePct(initialEstimate);

    if (samples.length > 0) {
      const targetSample =
        samples[Math.min(activeScenario.preferredSampleIndex, samples.length - 1)];
      if (targetSample) {
        setLoadingScan(true);
        analyzeSampleById(targetSample.id)
          .then((res) => {
            setLabScan(res);
            runEvaluation(res.p_h_given_e0 ?? res.calibrated_prior, initialEstimate);
          })
          .catch(() => {
            setLabScan(currentWorkspaceScan);
            const fallbackP =
              currentWorkspaceScan?.p_h_given_e0 ??
              currentWorkspaceScan?.calibrated_prior ??
              activeScenario.defaultImagePosterior;
            runEvaluation(fallbackP, initialEstimate);
          })
          .finally(() => {
            setLoadingScan(false);
          });
        return;
      }
    }
    const fallbackP =
      currentWorkspaceScan?.p_h_given_e0 ??
      currentWorkspaceScan?.calibrated_prior ??
      activeScenario.defaultImagePosterior;
    runEvaluation(fallbackP, initialEstimate);
  }, [scenarioIdx, samples, csvStats]);

  const handleCsvUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = "";
    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === "string" ? reader.result : "";
      const parsed = parseResponsesCsv(text);
      if (parsed.length === 0) {
        setCsvError(
          "No valid numeric estimates found in CSV. Use columns like estimate or human_probability (0-1 or 0-100)."
        );
        return;
      }
      setCsvError(null);
      setCsvFilename(file.name);
      setCsvRows(parsed);
    };
    reader.onerror = () => setCsvError("Failed to read CSV file.");
    reader.readAsText(file);
  };

  const handleClearCsv = () => {
    setCsvFilename(null);
    setCsvRows([]);
    setCsvError(null);
    setHumanEstimatePct(activeScenario.presetHumanPct);
    runEvaluation(effectiveImageP, activeScenario.presetHumanPct);
  };

  const humanPct = humanEstimatePct;
  const bayesPct = evaluation ? evaluation.bayesian_posterior * 100 : 84.6;

  const chartData = useMemo(() => {
    const width = 320;
    const baseY = 108;
    const peakHeight = 76;
    const toX = (pct: number) => (Math.max(0, Math.min(100, pct)) / 100) * width;

    const center = csvStats ? csvStats.mean : humanPct;
    const sigma = csvStats ? Math.max(4, csvStats.sd) : 8.5;

    const pts: string[] = [];
    for (let i = 0; i <= 64; i++) {
      const pct = (100 * i) / 64;
      const x = (i / 64) * width;
      const g = Math.exp(-0.5 * Math.pow((pct - center) / sigma, 2));
      const y = baseY - g * peakHeight;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }
    const linePath = `M ${pts.join(" L ")}`;
    const areaPath = `${linePath} L ${width},${baseY} L 0,${baseY} Z`;

    const bins = Array.from({ length: 10 }, () => 0);
    if (csvStats) {
      for (const v of csvStats.vals) {
        bins[Math.min(9, Math.max(0, Math.floor(v / 10)))] += 1;
      }
    }
    const maxBin = Math.max(1, ...bins);

    return {
      linePath,
      areaPath,
      humanX: toX(center),
      bayesX: toX(bayesPct),
      baseY,
      width,
      bins,
      maxBin,
      toX,
    };
  }, [humanPct, bayesPct, csvStats]);

  return (
    <div className="max-w-[1560px] w-full mx-auto px-4 sm:px-6 pb-12 pt-2 space-y-4 select-none">
      {/* Top Scenario Selector + CSV Controls */}
      <div className="glass-card rounded-2xl px-5 py-3.5 flex items-center justify-between gap-4 flex-wrap">
        <div className="flex items-center gap-2 flex-wrap">
          {CLINICAL_SCENARIOS.map((sc, idx) => {
            const active = idx === scenarioIdx;
            return (
              <button
                key={sc.id}
                type="button"
                onClick={() => setScenarioIdx(idx)}
                className={`px-3.5 py-1.5 rounded-full text-xs font-medium transition-all border ${
                  active
                    ? "bg-[#38BDF8] text-[#1E2736] border-[#7DD3FC] font-semibold shadow-sm"
                    : "bg-[#1F2A3B] text-[#CBD5E1] border-[#3E4F69] hover:bg-[#303E54] hover:text-[#F1F5F9]"
                }`}
              >
                {sc.shortTitle}
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-2.5 flex-wrap">
          {csvStats ? (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-mono bg-[#173D36] text-[#6EE7B7] border border-[#34D399]/35">
              <FileSpreadsheet size={13} />
              <span>
                {csvFilename} (N={csvStats.n})
              </span>
            </span>
          ) : (
            <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium bg-[#3D3520] text-[#FDE68A] border border-[#FBBF24]/35">
              <AlertTriangle size={12} />
              <span>Illustrative presets, not collected data</span>
            </span>
          )}

          <input
            ref={csvInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleCsvUpload}
            className="hidden"
          />

          <motion.button
            type="button"
            whileHover={{ scale: 1.02 }}
            whileTap={{ scale: 0.97 }}
            onClick={() => csvInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3.5 py-1.5 rounded-full bg-[#F1F5F9] hover:bg-white text-[#1E2736] text-xs font-semibold transition-colors"
          >
            <Upload size={13} />
            <span>Load Responses CSV</span>
          </motion.button>

          {csvStats && (
            <button
              type="button"
              onClick={handleClearCsv}
              className="flex items-center gap-1 px-3 py-1.5 rounded-full bg-[#432431] hover:bg-[#552D3D] text-[#FDA4AF] border border-[#FB7185]/40 text-xs font-medium"
            >
              <X size={12} />
              <span>Clear</span>
            </button>
          )}
        </div>
      </div>

      {csvError && (
        <div className="px-4 py-2.5 rounded-xl bg-[#432431] border border-[#FB7185]/45 text-xs font-mono text-[#FDA4AF] flex items-center justify-between">
          <span>{csvError}</span>
          <button type="button" onClick={() => setCsvError(null)}>
            <X size={14} />
          </button>
        </div>
      )}

      {/* Spacious 2-Column Bias Lab Layout */}
      <AnimatePresence mode="wait">
        <motion.div
          key={activeScenario.id}
          initial={{ opacity: 0, y: 10 }}
          animate={{ opacity: 1, y: 0 }}
          exit={{ opacity: 0, y: -10 }}
          transition={{ duration: 0.22 }}
          className="grid grid-cols-1 lg:grid-cols-12 gap-5"
        >
          {/* LEFT: Case Vignette + Interactive Slider */}
          <div className="lg:col-span-5 space-y-5">
            <div className="glass-card rounded-2xl p-5">
              <div className="flex items-center justify-between gap-2 mb-3">
                <h2 className="text-sm font-semibold text-[#F1F5F9]">
                  {activeScenario.caseLabel}
                </h2>
                <span className="text-xs font-mono text-[#7DD3FC] tabular-nums shrink-0">
                  P(H|E0) {(effectiveImageP * 100).toFixed(1)}%
                </span>
              </div>

              <div className="relative rounded-xl bg-[#111722] border border-[#3E4F69]/70 h-52 flex items-center justify-center overflow-hidden mb-4">
                {loadingScan ? (
                  <div className="flex items-center gap-2 text-xs font-mono text-[#9FB0C7]">
                    <RefreshCw size={14} className="animate-spin text-[#38BDF8]" />
                    <span>Loading scan…</span>
                  </div>
                ) : labScan ? (
                  <img
                    src={labScan.overlay_b64}
                    alt="Case Radiograph"
                    className="max-h-full max-w-full object-contain"
                  />
                ) : null}
              </div>

              <p className="text-xs text-[#CBD5E1] leading-relaxed mb-1.5">
                {activeScenario.complaint}
              </p>
              <p className="text-[11px] font-mono text-[#9FB0C7] mb-4">
                {activeScenario.objectiveFindings}
              </p>

              <div className="space-y-2 pt-3 border-t border-[#3E4F69]/60">
                {catalog.map((ev) => {
                  const st = activeScenario.evidenceStates[ev.id] ?? "unknown";
                  if (st === "unknown") return null;
                  return (
                    <div
                      key={ev.id}
                      className="flex items-center justify-between text-xs px-3 py-2 rounded-xl bg-[#1F2A3B] border border-[#3E4F69]/60"
                    >
                      <div className="flex items-center gap-2 text-[#F1F5F9]">
                        {st === "present" ? (
                          <CheckCircle2 size={14} className="text-[#7DD3FC] shrink-0" />
                        ) : (
                          <MinusCircle size={14} className="text-[#6EE7B7] shrink-0" />
                        )}
                        <span>{ev.label_en}</span>
                      </div>
                      <span className="font-mono text-[11px] text-[#9FB0C7] tabular-nums">
                        {st === "present"
                          ? `Present (${ev.present_lr.toFixed(2)}×)`
                          : `Absent (${ev.absent_lr.toFixed(2)}×)`}
                      </span>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="glass-card rounded-2xl p-5">
              <div className="flex items-center justify-between mb-1">
                <h3 className="text-sm font-semibold text-[#F1F5F9]">
                  Your Probability Estimate
                </h3>
                <span className="font-mono text-xl font-bold text-[#7DD3FC] tabular-nums">
                  {humanEstimatePct.toFixed(1)}%
                </span>
              </div>
              <p className="text-xs text-[#9FB0C7] mb-4">
                {csvStats
                  ? `Initialized to loaded CSV mean (${csvStats.mean.toFixed(
                      1
                    )}%, SD ${csvStats.sd.toFixed(1)}%). Drag to compare.`
                  : "Default presets (75%, 68%, 72%) are illustrative presets, not collected data."}
              </p>

              <input
                type="range"
                min={1}
                max={99}
                step={0.5}
                value={humanEstimatePct}
                onChange={(e) => setHumanEstimatePct(Number(e.target.value))}
                className="w-full sleek-slider mb-4"
              />

              <motion.button
                type="button"
                whileHover={{ scale: 1.01 }}
                whileTap={{ scale: 0.98 }}
                disabled={evaluating}
                onClick={() => runEvaluation(effectiveImageP, humanEstimatePct)}
                className="w-full py-2.5 rounded-xl bg-[#38BDF8] hover:bg-[#7DD3FC] text-[#1E2736] text-xs font-bold tracking-wide shadow-md shadow-[#38BDF8]/20 disabled:opacity-50 transition-colors"
              >
                {evaluating ? "Evaluating…" : "Update Bias Comparison"}
              </motion.button>
            </div>
          </div>

          {/* RIGHT: Comparison Metrics, Empirical/Preset Chart & Assessment */}
          <div className="lg:col-span-7 space-y-5">
            {evaluation && (
              <div className="glass-card rounded-2xl p-5">
                <div className="grid grid-cols-3 gap-4 pb-4 border-b border-[#3E4F69]/60">
                  <div className="p-3.5 rounded-xl bg-[#1F2A3B] border border-[#3E4F69]/60">
                    <div className="text-[11px] font-mono text-[#9FB0C7]">
                      {csvStats ? "CSV / ESTIMATE" : "PRESET / ESTIMATE"}
                    </div>
                    <div className="font-mono text-3xl font-bold text-[#7DD3FC] mt-1 tabular-nums">
                      {(evaluation.human_probability * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div className="p-3.5 rounded-xl bg-[#1F2A3B] border border-[#3E4F69]/60">
                    <div className="text-[11px] font-mono text-[#9FB0C7]">
                      NORMATIVE POSTERIOR
                    </div>
                    <div className="font-mono text-3xl font-bold text-[#6EE7B7] mt-1 tabular-nums">
                      {(evaluation.bayesian_posterior * 100).toFixed(1)}%
                    </div>
                  </div>

                  <div className="p-3.5 rounded-xl bg-[#1F2A3B] border border-[#3E4F69]/60">
                    <div className="text-[11px] font-mono text-[#9FB0C7]">
                      BIAS DELTA (Δ)
                    </div>
                    <div
                      className={`font-mono text-3xl font-bold mt-1 tabular-nums ${
                        evaluation.bias_category === "WELL_CALIBRATED"
                          ? "text-[#6EE7B7]"
                          : evaluation.bias_category === "OVERESTIMATION"
                          ? "text-[#FDA4AF]"
                          : "text-[#FDE68A]"
                      }`}
                    >
                      {evaluation.bias_delta >= 0 ? "+" : ""}
                      {(evaluation.bias_delta * 100).toFixed(1)}%
                    </div>
                  </div>
                </div>

                {/* Animated Dual-Point Discrepancy Bar */}
                <div className="pt-6 pb-2">
                  <div className="relative h-3 rounded-full bg-[#1F2A3B] ring-1 ring-[#3E4F69]">
                    <motion.div
                      animate={{
                        left: `${Math.min(humanPct, bayesPct)}%`,
                        width: `${Math.abs(bayesPct - humanPct)}%`,
                      }}
                      transition={{ type: "spring", stiffness: 260, damping: 26 }}
                      className="absolute top-0 bottom-0 rounded-full bg-[#38BDF8]/40"
                    />
                    <motion.div
                      animate={{ left: `${humanPct}%` }}
                      transition={{ type: "spring", stiffness: 260, damping: 26 }}
                      className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-[#38BDF8] border-2 border-[#F1F5F9]"
                    />
                    <motion.div
                      animate={{ left: `${bayesPct}%` }}
                      transition={{ type: "spring", stiffness: 260, damping: 26 }}
                      className="absolute top-1/2 -translate-y-1/2 -translate-x-1/2 w-4 h-4 rounded-full bg-[#34D399] border-2 border-[#F1F5F9]"
                    />
                  </div>
                  <div className="flex justify-between text-[11px] font-mono text-[#CBD5E1] mt-2">
                    <span>0%</span>
                    <span>Combined LR (Λ): {jointLr.toFixed(2)}×</span>
                    <span>100%</span>
                  </div>
                </div>
              </div>
            )}

            {/* Calibration Graph Card */}
            <div className="glass-card rounded-2xl p-5">
              <div className="flex items-center justify-between gap-2 flex-wrap mb-3">
                <h3 className="text-sm font-semibold text-[#F1F5F9]">
                  {csvStats
                    ? `Empirical CSV Distribution (N = ${csvStats.n})`
                    : "Preset vs. Normative Posterior"}
                </h3>
                <span className="text-[11px] font-mono text-[#9FB0C7]">
                  {csvStats
                    ? `Median ${csvStats.median.toFixed(1)}% • SD ${csvStats.sd.toFixed(1)}%`
                    : "Illustrative preset curve (not collected data)"}
                </span>
              </div>

              <div className="rounded-xl bg-[#1F2A3B] border border-[#3E4F69]/70 p-4">
                <svg
                  viewBox="0 0 320 132"
                  className="w-full h-40 overflow-visible"
                  aria-label="Calibration Distribution"
                >
                  <defs>
                    <linearGradient id="studioBell" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.34" />
                      <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.03" />
                    </linearGradient>
                  </defs>

                  <line
                    x1="0"
                    y1={chartData.baseY}
                    x2="320"
                    y2={chartData.baseY}
                    stroke="#3E4F69"
                    strokeWidth="1.2"
                  />

                  {csvStats ? (
                    <>
                      {chartData.bins.map((count, idx) => {
                        if (count === 0) return null;
                        const barH = (count / chartData.maxBin) * 72;
                        const barW = 320 / 10 - 4;
                        const x = idx * (320 / 10) + 2;
                        return (
                          <rect
                            key={idx}
                            x={x}
                            y={chartData.baseY - barH}
                            width={barW}
                            height={barH}
                            fill="#38BDF8"
                            fillOpacity="0.45"
                            stroke="#7DD3FC"
                            strokeWidth="0.9"
                            rx="3"
                          />
                        );
                      })}
                      {csvStats.vals.map((v, idx) => (
                        <circle
                          key={idx}
                          cx={chartData.toX(v)}
                          cy={chartData.baseY - 3}
                          r="2.4"
                          fill="#F1F5F9"
                        />
                      ))}
                    </>
                  ) : (
                    <>
                      <path d={chartData.areaPath} fill="url(#studioBell)" />
                      <path
                        d={chartData.linePath}
                        fill="none"
                        stroke="#7DD3FC"
                        strokeWidth="1.75"
                        strokeDasharray="4,3"
                      />
                    </>
                  )}

                  <line
                    x1={chartData.humanX}
                    y1="14"
                    x2={chartData.humanX}
                    y2={chartData.baseY}
                    stroke="#7DD3FC"
                    strokeWidth="1.4"
                    strokeDasharray="3,3"
                  />
                  <text
                    x={Math.max(60, Math.min(260, chartData.humanX - 6))}
                    y="12"
                    textAnchor="end"
                    fill="#7DD3FC"
                    fontSize="9"
                    fontFamily="Inter"
                  >
                    {csvStats
                      ? `CSV Mean ${csvStats.mean.toFixed(1)}%`
                      : `Preset ${humanPct.toFixed(0)}%`}
                  </text>

                  <line
                    x1={chartData.bayesX}
                    y1="14"
                    x2={chartData.bayesX}
                    y2={chartData.baseY}
                    stroke="#34D399"
                    strokeWidth="2"
                  />
                  <text
                    x={Math.min(314, Math.max(65, chartData.bayesX + 5))}
                    y="23"
                    textAnchor={chartData.bayesX > 220 ? "end" : "start"}
                    fill="#6EE7B7"
                    fontSize="9"
                    fontFamily="Inter"
                  >
                    Normative {bayesPct.toFixed(1)}%
                  </text>

                  {[0, 20, 40, 60, 80, 100].map((tick) => (
                    <text
                      key={tick}
                      x={(tick / 100) * 320}
                      y="122"
                      textAnchor="middle"
                      fill="#9FB0C7"
                      fontSize="8.5"
                      fontFamily="JetBrains Mono"
                    >
                      {tick}%
                    </text>
                  ))}
                </svg>
              </div>
            </div>

            {evaluation && (
              <div className="glass-card rounded-2xl p-5 space-y-2">
                <div className="text-sm font-semibold text-[#F1F5F9]">
                  {evaluation.bias_title}
                </div>
                <p className="text-xs text-[#CBD5E1] leading-relaxed">
                  {evaluation.cognitive_explanation}
                </p>
                <p className="text-[11px] font-mono text-[#9FB0C7] pt-2 border-t border-[#3E4F69]/60">
                  CSV format: <code>estimate</code> (or <code>human_probability</code>),
                  optional <code>scenario_id</code>, <code>participant_id</code>.
                </p>
              </div>
            )}
          </div>
        </motion.div>
      </AnimatePresence>
    </div>
  );
};
