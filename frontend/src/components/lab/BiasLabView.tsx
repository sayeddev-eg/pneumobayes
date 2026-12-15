import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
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

// These default human estimates (75%, 68%, 72%) are illustrative presets only,
// not empirically collected clinician data.
const CLINICAL_SCENARIOS: ClinicalScenario[] = [
  {
    id: "scenario_conservatism",
    caseLabel: "Case #01 — Borderline Scan + Fever & Productive Cough",
    complaint: "Acute fever, productive cough, and mild respiratory discomfort for 3 days.",
    objectiveFindings: "Temp: 38.9°C | SpO2: 95% on room air | Productive sputum",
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
    caseLabel: "Case #02 — Low Image Posterior + Isolated Fever",
    complaint: "Recent onset of fever and cough with minimal radiographic opacity.",
    objectiveFindings: "Temp: 38.6°C | SpO2: 97% (Normal) | Clear auscultation",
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
    caseLabel: "Case #03 — Ambiguous Scan + Dyspnea & Hypoxemia",
    complaint: "Progressive shortness of breath and pleuritic chest pain.",
    objectiveFindings: "Temp: 37.4°C | SpO2: 91% (<94%) | Tachypnea 26/min",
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
  // Treat values in [0, 1] as probabilities unless explicitly suffixed with '%'
  if (!raw.trim().endsWith("%") && num <= 1.0) {
    return Math.max(0, Math.min(100, num * 100));
  }
  if (num <= 100.0) {
    return num;
  }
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

  if (estimateCol === -1) {
    estimateCol = 0;
  }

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
          "No valid numeric estimates found in CSV. Use columns such as estimate or human_probability (0-1 or 0-100)."
        );
        return;
      }
      setCsvError(null);
      setCsvFilename(file.name);
      setCsvRows(parsed);
    };
    reader.onerror = () => {
      setCsvError("Failed to read CSV file.");
    };
    reader.readAsText(file);
  };

  const handleClearCsv = () => {
    setCsvFilename(null);
    setCsvRows([]);
    setCsvError(null);
    setHumanEstimatePct(activeScenario.presetHumanPct);
    runEvaluation(effectiveImageP, activeScenario.presetHumanPct);
  };

  const handleCycleScenario = () => {
    setScenarioIdx((idx) => (idx + 1) % CLINICAL_SCENARIOS.length);
  };

  const humanPct = humanEstimatePct;
  const bayesPct = evaluation ? evaluation.bayesian_posterior * 100 : 84.6;
  const deltaPct = evaluation ? evaluation.bias_delta * 100 : humanPct - bayesPct;

  const chartData = useMemo(() => {
    const minX = 0;
    const maxX = 100;
    const width = 280;
    const baseY = 105;
    const peakHeight = 76;

    const toX = (pct: number) =>
      ((Math.max(minX, Math.min(maxX, pct)) - minX) / (maxX - minX)) * width;

    const center = csvStats ? csvStats.mean : humanPct;
    const sigma = csvStats ? Math.max(4, csvStats.sd) : 8.5;

    const pts: string[] = [];
    for (let i = 0; i <= 60; i++) {
      const pct = minX + ((maxX - minX) * i) / 60;
      const x = (i / 60) * width;
      const g = Math.exp(-0.5 * Math.pow((pct - center) / sigma, 2));
      const y = baseY - g * peakHeight;
      pts.push(`${x.toFixed(1)},${y.toFixed(1)}`);
    }

    const linePath = `M ${pts.join(" L ")}`;
    const areaPath = `${linePath} L ${width},${baseY} L 0,${baseY} Z`;

    // Empirical histogram bins (10 bins of 10%) when CSV is loaded
    const bins = Array.from({ length: 10 }, () => 0);
    if (csvStats) {
      for (const v of csvStats.vals) {
        const idx = Math.min(9, Math.max(0, Math.floor(v / 10)));
        bins[idx] += 1;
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
    <div className="flex-1 flex flex-col h-[calc(100vh-56px)] bg-[#070A0F] p-3.5 gap-3 overflow-hidden select-none">
      {/* Sub-header Bar */}
      <div className="flex items-center justify-between px-4 py-2 rounded-md bg-[#0E131D] border border-[#1E2736] shrink-0 gap-3 flex-wrap">
        <div>
          <div className="flex items-center gap-2.5">
            <span className="text-[13px] font-bold tracking-wide text-[#F0F6FC]">
              BAYESIAN BIAS LAB
            </span>
            {csvStats ? (
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#0D2818] text-[#3FB950] border border-[#238636]/60">
                CSV Data Loaded: {csvFilename} (N={csvStats.n})
              </span>
            ) : (
              <span className="px-2 py-0.5 rounded text-[10px] font-mono bg-[#2D210F] text-[#D29922] border border-[#D29922]/50">
                Illustrative presets, not collected data
              </span>
            )}
          </div>
          <div className="text-[11px] text-[#8B949E]">
            Subjective Probability Estimates vs. Normative Posterior Given the Stated Likelihoods
          </div>
        </div>

        <div className="flex items-center gap-2">
          <input
            ref={csvInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleCsvUpload}
            className="hidden"
          />

          <button
            type="button"
            onClick={() => csvInputRef.current?.click()}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#131B26] hover:bg-[#1A2535] text-[#E6EDF3] border border-[#263244] text-[11px] font-medium transition-colors"
          >
            <Upload size={12} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Load Responses CSV</span>
          </button>

          {csvStats && (
            <button
              type="button"
              onClick={handleClearCsv}
              className="flex items-center gap-1 px-2.5 py-1.5 rounded bg-[#321418] hover:bg-[#44191F] text-[#F85149] border border-[#F85149]/40 text-[11px] font-medium transition-colors"
            >
              <X size={12} strokeWidth={1.75} />
              <span>Clear CSV</span>
            </button>
          )}

          <button
            type="button"
            onClick={handleCycleScenario}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#162238] hover:bg-[#1E2F4D] text-[#F0F6FC] border border-[#2563EB]/80 text-[11px] font-medium transition-colors"
          >
            <RefreshCw size={12} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Switch Scenario ({scenarioIdx + 1}/{CLINICAL_SCENARIOS.length})</span>
          </button>
        </div>
      </div>

      {csvError && (
        <div className="px-3.5 py-1.5 rounded bg-[#321418] border border-[#F85149]/50 text-[11px] font-mono text-[#F85149] flex items-center justify-between shrink-0">
          <span>{csvError}</span>
          <button type="button" onClick={() => setCsvError(null)}>
            <X size={13} />
          </button>
        </div>
      )}

      {/* 3-Column Bias Lab Grid */}
      <div className="flex-1 grid grid-cols-12 gap-3.5 min-h-0 overflow-hidden">
        {/* COLUMN 1: Case Study Dossier & Active Symptoms */}
        <section className="col-span-4 bg-[#0E131D] border border-[#1E2736] rounded-md p-4 flex flex-col justify-between overflow-y-auto">
          <div>
            <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC] pb-2.5 mb-3 border-b border-[#1E2736]">
              CASE STUDY DOSSIER • {labScan?.filename ?? "TEST SCAN"}
            </div>

            <div className="relative bg-[#000000] border border-[#1E2736] rounded-md h-44 flex items-center justify-center p-2 mb-3 overflow-hidden">
              {loadingScan ? (
                <span className="text-[11px] font-mono text-[#8B949E]">
                  Loading X-Ray...
                </span>
              ) : labScan ? (
                <img
                  src={labScan.overlay_b64}
                  alt="Case Radiograph"
                  className="max-h-full max-w-full object-contain rounded"
                />
              ) : null}
              <span className="absolute bottom-2 left-1/2 -translate-x-1/2 px-2.5 py-0.5 rounded bg-[#0E1420]/90 border border-[#263244] text-[10px] font-mono text-[#C9D1D9] whitespace-nowrap">
                Frontal Radiograph • Grad-CAM Activation
              </span>
            </div>

            <div className="bg-[#111722] border border-[#1E2736] rounded-md p-3 mb-3 space-y-2 text-[11px]">
              <div>
                <div className="font-semibold text-[#F0F6FC]">Scenario:</div>
                <div className="text-[#38BDF8] text-[10px] font-mono">
                  {activeScenario.caseLabel}
                </div>
              </div>
              <div>
                <div className="font-semibold text-[#F0F6FC]">Clinical Presentation:</div>
                <div className="text-[#8B949E]">{activeScenario.complaint}</div>
              </div>
              <div>
                <div className="font-semibold text-[#F0F6FC]">Objective Findings:</div>
                <div className="text-[#8B949E] font-mono text-[10px]">
                  {activeScenario.objectiveFindings}
                </div>
              </div>
              <div>
                <div className="font-semibold text-[#F0F6FC]">
                  Image Posterior P(H | E0):
                </div>
                <div className="text-[#38BDF8] font-mono font-semibold tabular-nums">
                  P(H | E0) = {(effectiveImageP * 100).toFixed(1)}% (prior for E1–E5)
                </div>
              </div>
            </div>
          </div>

          <div className="bg-[#111722] border border-[#1E2736] rounded-md p-3">
            <div className="text-[12px] font-semibold text-[#F0F6FC] mb-2">
              Active Symptoms (E1–E5)
            </div>
            <div className="space-y-1.5 text-[11px]">
              {catalog.map((ev) => {
                const st = activeScenario.evidenceStates[ev.id] ?? "unknown";
                return (
                  <div key={ev.id} className="flex items-center gap-2">
                    {st === "present" ? (
                      <CheckCircle2
                        size={13}
                        strokeWidth={2}
                        className="text-[#3FB950] shrink-0"
                      />
                    ) : st === "absent" ? (
                      <MinusCircle
                        size={13}
                        strokeWidth={2}
                        className="text-[#38BDF8] shrink-0"
                      />
                    ) : (
                      <span className="w-3.5 text-center text-[#8B949E] font-mono">
                        —
                      </span>
                    )}
                    <span
                      className={
                        st === "unknown"
                          ? "text-[#8B949E] truncate"
                          : "text-[#E6EDF3] truncate"
                      }
                    >
                      {ev.label_en} —{" "}
                      {st === "present" ? (
                        <span className="font-mono text-[10px] text-[#C9D1D9]">
                          Present (P(E|H)={ev.p_given_pneumonia.toFixed(2)}, LR=
                          {ev.present_lr.toFixed(2)})
                        </span>
                      ) : st === "absent" ? (
                        <span className="font-mono text-[10px] text-[#C9D1D9]">
                          Absent (LR={ev.absent_lr.toFixed(2)})
                        </span>
                      ) : (
                        <span className="text-[#8B949E]">Unreported</span>
                      )}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        </section>

        {/* COLUMN 2: Physician Subjective Estimation Lab */}
        <section className="col-span-4 bg-[#0E131D] border border-[#1E2736] rounded-md p-4 flex flex-col justify-between overflow-y-auto">
          <div>
            <div className="pb-2.5 mb-3 border-b border-[#1E2736]">
              <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC]">
                SUBJECTIVE ESTIMATION LAB
              </div>
              <div className="text-[11px] text-[#8B949E]">
                Compare a manual or CSV-loaded estimate against the normative posterior given the stated likelihoods
              </div>
            </div>

            {!csvStats ? (
              <div className="mb-3 px-3 py-2 rounded bg-[#2D210F]/60 border border-[#D29922]/50 text-[10px] font-mono text-[#D29922]">
                Default slider values (75%, 68%, 72%) are illustrative presets, not collected data. Adjust manually or load real responses via CSV.
              </div>
            ) : (
              <div className="mb-3 px-3 py-2 rounded bg-[#0D2818]/60 border border-[#238636]/60 text-[10px] font-mono text-[#3FB950] space-y-0.5 tabular-nums">
                <div>
                  Loaded CSV cohort ({csvFilename}): N={csvStats.n} | Mean=
                  {csvStats.mean.toFixed(1)}% | Median={csvStats.median.toFixed(1)}% | SD=
                  {csvStats.sd.toFixed(1)}%
                </div>
                <div className="text-[#8B949E]">
                  Slider initialized to empirical CSV mean; adjust below to test individual values.
                </div>
              </div>
            )}

            <p className="text-[12px] text-center font-medium text-[#E6EDF3] px-2 mb-4">
              Probability estimate for Pneumonia given scan E0 &amp; active symptoms:
            </p>

            {/* Slider with Floating Tooltip Badge */}
            <div className="relative pt-8 pb-2 px-2">
              <div
                className="absolute top-0 -translate-x-1/2 px-2 py-0.5 rounded bg-[#162238] border border-[#38BDF8]/70 font-mono text-[11px] font-bold text-[#F0F6FC] tabular-nums pointer-events-none"
                style={{ left: `${humanEstimatePct}%` }}
              >
                {humanEstimatePct.toFixed(1)}%
              </div>

              <input
                type="range"
                min={1}
                max={99}
                step={0.5}
                value={humanEstimatePct}
                onChange={(e) => setHumanEstimatePct(Number(e.target.value))}
                className="w-full h-2 bg-[#1E2736] accent-[#38BDF8] rounded-lg cursor-pointer"
              />
            </div>

            <div className="text-center mb-3.5">
              <div className="text-[12px] font-semibold text-[#F0F6FC] tabular-nums">
                {csvStats ? "Evaluated Estimate" : "Preset / Manual Estimate"}:{" "}
                {humanEstimatePct.toFixed(1)}%
              </div>
              <div className="text-[11px] text-[#8B949E] tabular-nums mt-0.5">
                Image posterior P(H|E0) = {(effectiveImageP * 100).toFixed(1)}% +
                active clinical findings.
              </div>
            </div>

            <button
              type="button"
              disabled={evaluating}
              onClick={() => runEvaluation(effectiveImageP, humanEstimatePct)}
              className="w-full py-2.5 px-4 rounded-md bg-[#162238] hover:bg-[#1E2F4D] border border-[#2563EB] text-[#F0F6FC] font-mono text-[12px] font-semibold tracking-wide transition-colors mb-4"
            >
              <div>EVALUATE COGNITIVE BIAS</div>
              <div className="text-[10px] font-normal text-[#8B949E]">
                [CLICK TO UPDATE COMPARISON]
              </div>
            </button>
          </div>

          {evaluation && (
            <div className="bg-[#111722] border border-[#263244] rounded-md p-3.5 space-y-3">
              <div className="grid grid-cols-2 divide-x divide-[#1E2736] text-center pb-3 border-b border-[#1E2736]">
                <div>
                  <div className="text-[10px] font-mono text-[#8B949E] uppercase">
                    {csvStats ? "CSV / HUMAN ESTIMATE:" : "PRESET / HUMAN:"}
                  </div>
                  <div className="font-mono text-2xl font-bold text-[#38BDF8] mt-1 tabular-nums">
                    {(evaluation.human_probability * 100).toFixed(1)}%
                  </div>
                </div>

                <div>
                  <div className="text-[10px] font-mono text-[#8B949E] uppercase">
                    NORMATIVE POSTERIOR:
                  </div>
                  <div className="font-mono text-2xl font-bold text-[#F0F6FC] mt-1 tabular-nums">
                    {(evaluation.bayesian_posterior * 100).toFixed(1)}%
                  </div>
                </div>
              </div>

              <div className="text-center pb-2.5 border-b border-[#1E2736]">
                <div className="text-[10px] font-mono text-[#8B949E] uppercase">
                  BIAS DELTA (Δ_Bias):
                </div>
                <div
                  className={`font-mono text-2xl font-bold mt-0.5 tabular-nums ${
                    evaluation.bias_category === "WELL_CALIBRATED"
                      ? "text-[#3FB950]"
                      : evaluation.bias_category === "OVERESTIMATION"
                      ? "text-[#F85149]"
                      : "text-[#D29922]"
                  }`}
                >
                  {evaluation.bias_delta >= 0 ? "+" : ""}
                  {(evaluation.bias_delta * 100).toFixed(1)}%
                </div>

                <div className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full bg-[#2D210F] border border-[#D29922]/60 text-[#D29922] text-[10px] font-medium mt-1.5">
                  <AlertTriangle size={11} strokeWidth={1.75} />
                  <span>
                    {evaluation.bias_category === "WELL_CALIBRATED"
                      ? "Well-Calibrated Judgment"
                      : evaluation.bias_category === "OVERESTIMATION"
                      ? "Overestimation / Symptom Salience"
                      : "Underestimation / Base-Rate Neglect"}
                  </span>
                </div>
              </div>

              <div>
                <div className="text-[10px] font-mono font-semibold uppercase text-[#F85149] mb-0.5">
                  COGNITIVE ASSESSMENT:
                </div>
                <div className="text-[12px] font-semibold text-[#F0F6FC] mb-1">
                  {evaluation.bias_title}
                </div>
                <p className="text-[11px] text-[#8B949E] leading-relaxed">
                  {evaluation.cognitive_explanation}
                </p>
              </div>
            </div>
          )}
        </section>

        {/* COLUMN 3: Calibration Distribution & Empirical CSV Plot */}
        <section className="col-span-4 bg-[#0E131D] border border-[#1E2736] rounded-md p-4 flex flex-col justify-between overflow-y-auto">
          <div>
            <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC] pb-2.5 mb-3 border-b border-[#1E2736]">
              CALIBRATION COMPARISON
            </div>

            <div className="bg-[#090D14] border border-[#1E2736] rounded-md p-3 mb-3">
              <svg
                viewBox="0 0 280 134"
                className="w-full h-36 overflow-visible"
                aria-label="Calibration Comparison Graph"
              >
                <defs>
                  <linearGradient id="bellFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.35" />
                    <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.02" />
                  </linearGradient>
                </defs>

                {/* Grid baseline */}
                <line
                  x1="0"
                  y1={chartData.baseY}
                  x2="280"
                  y2={chartData.baseY}
                  stroke="#263244"
                  strokeWidth="1"
                />

                {csvStats ? (
                  <>
                    {/* Empirical histogram bars from loaded CSV */}
                    {chartData.bins.map((count, idx) => {
                      if (count === 0) return null;
                      const barH = (count / chartData.maxBin) * 70;
                      const barW = 280 / 10 - 3;
                      const x = idx * (280 / 10) + 1.5;
                      return (
                        <rect
                          key={idx}
                          x={x}
                          y={chartData.baseY - barH}
                          width={barW}
                          height={barH}
                          fill="#38BDF8"
                          fillOpacity="0.45"
                          stroke="#38BDF8"
                          strokeWidth="0.75"
                          rx="1"
                        />
                      );
                    })}
                    {/* Individual response ticks */}
                    {csvStats.vals.map((v, idx) => (
                      <circle
                        key={idx}
                        cx={chartData.toX(v)}
                        cy={chartData.baseY - 2}
                        r="2"
                        fill="#7DD3FC"
                      />
                    ))}
                  </>
                ) : (
                  <>
                    {/* Illustrative preset reference curve (not collected data) */}
                    <path d={chartData.areaPath} fill="url(#bellFill)" />
                    <path
                      d={chartData.linePath}
                      fill="none"
                      stroke="#38BDF8"
                      strokeWidth="1.75"
                      strokeDasharray="4,3"
                    />
                  </>
                )}

                {/* Human / CSV mean dashed vertical line */}
                <line
                  x1={chartData.humanX}
                  y1="14"
                  x2={chartData.humanX}
                  y2={chartData.baseY}
                  stroke="#8B949E"
                  strokeWidth="1.2"
                  strokeDasharray="3,3"
                />
                <text
                  x={Math.max(55, Math.min(225, chartData.humanX - 5))}
                  y="11"
                  textAnchor="end"
                  fill="#38BDF8"
                  fontSize="8.5"
                  fontFamily="Inter"
                >
                  {csvStats
                    ? `CSV Mean (${csvStats.mean.toFixed(1)}%)`
                    : `Preset (${humanPct.toFixed(0)}%)`}
                </text>

                {/* Normative Posterior solid green vertical line */}
                <line
                  x1={chartData.bayesX}
                  y1="14"
                  x2={chartData.bayesX}
                  y2={chartData.baseY}
                  stroke="#3FB950"
                  strokeWidth="1.75"
                />
                <text
                  x={Math.min(276, Math.max(55, chartData.bayesX + 4))}
                  y="21"
                  textAnchor={chartData.bayesX > 180 ? "end" : "start"}
                  fill="#3FB950"
                  fontSize="8.5"
                  fontFamily="Inter"
                >
                  Normative: {bayesPct.toFixed(1)}%
                </text>

                {/* X-axis ticks */}
                {[0, 20, 40, 60, 80, 100].map((tick) => {
                  const tx = (tick / 100) * 280;
                  return (
                    <text
                      key={tick}
                      x={tx}
                      y="118"
                      textAnchor="middle"
                      fill="#8B949E"
                      fontSize="8"
                      fontFamily="JetBrains Mono"
                    >
                      {tick}%
                    </text>
                  );
                })}
                <text
                  x="140"
                  y="131"
                  textAnchor="middle"
                  fill="#8B949E"
                  fontSize="8"
                  fontFamily="Inter"
                >
                  {csvStats
                    ? `Empirical CSV Distribution (N=${csvStats.n})`
                    : "Illustrative preset curve (not collected data)"}
                </text>
              </svg>
            </div>

            {/* Formula & Independence Caveat Box */}
            <div className="bg-[#111722] border border-[#1E2736] rounded-md p-3 mb-3">
              <div className="text-[12px] font-semibold text-[#F0F6FC] mb-1">
                Sequential Updating Rule &amp; CSV Format
              </div>
              <p className="text-[11px] text-[#8B949E] leading-relaxed mb-2">
                Updates start from image posterior P(H|E0) and multiply conditional
                likelihood ratios sequentially, assuming conditional independence
                (correlated symptoms can overstate confidence):
              </p>
              <div className="bg-[#090D14] border border-[#1E2736] rounded px-3 py-2 font-mono text-[10.5px] text-center text-[#E6EDF3] mb-2">
                P(H|E0..En) = [ P · LR ] / [ P · LR + (1 − P) ]
              </div>
              <div className="text-[11px] font-mono text-[#C9D1D9] tabular-nums mb-1.5">
                Combined Likelihood Ratio (Λ):{" "}
                <strong className="text-[#38BDF8]">{jointLr.toFixed(2)}</strong>
              </div>
              <div className="text-[10px] font-mono text-[#8B949E]">
                CSV columns: <code>estimate</code> (or <code>human_probability</code>),
                optional <code>scenario_id</code>, <code>participant_id</code>
              </div>
            </div>
          </div>

          {/* Interactive Dual-Point Calibration Gauge */}
          <div>
            <div className="text-[12px] font-semibold text-[#F0F6FC] mb-2">
              Estimate vs. Normative Posterior Gauge
            </div>

            <div className="bg-[#090D14] border border-[#1E2736] rounded-md p-3">
              <div className="relative pt-5 pb-7">
                <div className="w-full h-2.5 rounded-full bg-[#162238] border border-[#263244] relative">
                  <div
                    className="absolute top-0 bottom-0 bg-[#38BDF8]/40 rounded-full"
                    style={{
                      left: `${Math.min(humanPct, bayesPct)}%`,
                      width: `${Math.abs(bayesPct - humanPct)}%`,
                    }}
                  />
                </div>

                <div
                  className="absolute top-[17px] -translate-x-1/2 flex flex-col items-center"
                  style={{ left: `${humanPct}%` }}
                >
                  <span className="absolute -top-5 text-[9px] font-mono text-[#38BDF8] whitespace-nowrap tabular-nums">
                    {csvStats ? "CSV/Est" : "Preset"} ({humanPct.toFixed(0)}%)
                  </span>
                  <div className="w-3.5 h-3.5 rounded-full bg-[#2563EB] border-2 border-[#F0F6FC]" />
                </div>

                <div
                  className="absolute top-[17px] -translate-x-1/2 flex flex-col items-center"
                  style={{ left: `${bayesPct}%` }}
                >
                  <span className="absolute -top-5 text-[9px] font-mono text-[#3FB950] whitespace-nowrap tabular-nums">
                    Normative ({bayesPct.toFixed(1)}%)
                  </span>
                  <div className="w-3.5 h-3.5 rounded-full bg-[#10B981] border-2 border-[#F0F6FC]" />
                </div>

                <div className="flex justify-between items-center text-[10px] font-mono text-[#8B949E] mt-2">
                  <span>0%</span>
                  <span className="text-[#F0F6FC] font-semibold tabular-nums">
                    {deltaPct >= 0 ? "+" : ""}
                    {deltaPct.toFixed(1)}% Discrepancy Margin
                  </span>
                  <span>100%</span>
                </div>
              </div>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
