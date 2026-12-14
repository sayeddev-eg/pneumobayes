import React, { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  MinusCircle,
  RefreshCw,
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
  defaultPrior: number;
  preferredSampleIndex: number;
  defaultHumanPct: number;
  evidenceStates: Record<string, EvidenceState>;
}

const CLINICAL_SCENARIOS: ClinicalScenario[] = [
  {
    id: "scenario_conservatism",
    caseLabel: "Case #01 — Borderline Scan + Fever & Productive Cough",
    complaint: "Acute fever, productive cough, and mild respiratory discomfort for 3 days.",
    objectiveFindings: "Temp: 38.9°C | SpO2: 95% on room air | Productive sputum",
    defaultPrior: 0.48,
    preferredSampleIndex: 1,
    defaultHumanPct: 75,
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
    caseLabel: "Case #02 — Low Baseline Prior + Isolated Fever",
    complaint: "Recent onset of fever and cough with minimal radiographic opacity.",
    objectiveFindings: "Temp: 38.6°C | SpO2: 97% (Normal) | Clear auscultation",
    defaultPrior: 0.12,
    preferredSampleIndex: 0,
    defaultHumanPct: 68,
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
    defaultPrior: 0.54,
    preferredSampleIndex: 3,
    defaultHumanPct: 72,
    evidenceStates: {
      E1: "unknown",
      E2: "unknown",
      E3: "present",
      E4: "present",
      E5: "present",
    },
  },
];

export const BiasLabView: React.FC<BiasLabViewProps> = ({
  catalog,
  samples,
  currentWorkspaceScan,
}) => {
  const [scenarioIdx, setScenarioIdx] = useState<number>(0);
  const [labScan, setLabScan] = useState<AnalyzeResponse | null>(currentWorkspaceScan);
  const [loadingScan, setLoadingScan] = useState<boolean>(false);
  const [humanEstimatePct, setHumanEstimatePct] = useState<number>(
    CLINICAL_SCENARIOS[0].defaultHumanPct
  );
  const [evaluation, setEvaluation] = useState<BiasEvaluateResponse | null>(null);
  const [evaluating, setEvaluating] = useState<boolean>(false);

  const activeScenario = CLINICAL_SCENARIOS[scenarioIdx] ?? CLINICAL_SCENARIOS[0];
  const effectivePrior = labScan?.calibrated_prior ?? activeScenario.defaultPrior;

  const jointLr = useMemo(() => {
    let prod = 1.0;
    for (const ev of catalog) {
      const st = activeScenario.evidenceStates[ev.id] ?? "unknown";
      if (st === "present") prod *= ev.present_lr;
      else if (st === "absent") prod *= ev.absent_lr;
    }
    return prod;
  }, [catalog, activeScenario]);

  const runEvaluation = async (priorVal: number, humanPctVal: number) => {
    setEvaluating(true);
    try {
      const res = await evaluateCognitiveBias(
        priorVal,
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
    setHumanEstimatePct(activeScenario.defaultHumanPct);
    if (samples.length > 0) {
      const targetSample =
        samples[Math.min(activeScenario.preferredSampleIndex, samples.length - 1)];
      if (targetSample) {
        setLoadingScan(true);
        analyzeSampleById(targetSample.id)
          .then((res) => {
            setLabScan(res);
            runEvaluation(res.calibrated_prior, activeScenario.defaultHumanPct);
          })
          .catch(() => {
            setLabScan(currentWorkspaceScan);
            const fallbackP =
              currentWorkspaceScan?.calibrated_prior ?? activeScenario.defaultPrior;
            runEvaluation(fallbackP, activeScenario.defaultHumanPct);
          })
          .finally(() => {
            setLoadingScan(false);
          });
        return;
      }
    }
    const fallbackP =
      currentWorkspaceScan?.calibrated_prior ?? activeScenario.defaultPrior;
    runEvaluation(fallbackP, activeScenario.defaultHumanPct);
  }, [scenarioIdx, samples]);

  const handleCycleScenario = () => {
    setScenarioIdx((idx) => (idx + 1) % CLINICAL_SCENARIOS.length);
  };

  const humanPct = humanEstimatePct;
  const bayesPct = evaluation ? evaluation.bayesian_posterior * 100 : 84.6;
  const deltaPct = evaluation ? evaluation.bias_delta * 100 : humanPct - bayesPct;

  // Generate SVG Bell Curve Path centered around Human Estimate on [35%..100%] axis
  const bellCurvePoints = useMemo(() => {
    const minX = 35;
    const maxX = 100;
    const width = 280;
    const height = 115;
    const baseY = 105;
    const peakHeight = 78;
    const center = Math.max(42, Math.min(92, humanPct));
    const sigma = 8.5;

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
    const humanX = ((center - minX) / (maxX - minX)) * width;
    const clampedBayes = Math.max(minX, Math.min(maxX, bayesPct));
    const bayesX = ((clampedBayes - minX) / (maxX - minX)) * width;
    return { linePath, areaPath, humanX, bayesX, baseY, width, height };
  }, [humanPct, bayesPct]);

  return (
    <div className="flex-1 flex flex-col h-[calc(100vh-56px)] bg-[#070A0F] p-3.5 gap-3 overflow-hidden select-none">
      {/* Sub-header Bar */}
      <div className="flex items-center justify-between px-4 py-2 rounded-md bg-[#0E131D] border border-[#1E2736] shrink-0">
        <div>
          <div className="text-[13px] font-bold tracking-wide text-[#F0F6FC]">
            BAYESIAN BIAS LAB
          </div>
          <div className="text-[11px] text-[#8B949E]">
            Cognitive Bias &amp; Probabilistic Calibration Workstation
          </div>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-[11px] font-mono text-[#C9D1D9]">
            SCENARIO:{" "}
            <strong className="text-[#38BDF8]">{activeScenario.caseLabel}</strong>
          </span>

          <button
            type="button"
            onClick={handleCycleScenario}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded bg-[#162238] hover:bg-[#1E2F4D] text-[#F0F6FC] border border-[#2563EB]/80 text-[11px] font-medium transition-colors"
          >
            <RefreshCw size={12} strokeWidth={1.75} className="text-[#38BDF8]" />
            <span>Switch Scenario / Next Case</span>
          </button>
        </div>
      </div>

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
                <div className="font-semibold text-[#F0F6FC]">CNN Baseline Prior:</div>
                <div className="text-[#38BDF8] font-mono font-semibold tabular-nums">
                  P(H) = {(effectivePrior * 100).toFixed(1)}% (DenseNet121 Calibrated Prior)
                </div>
              </div>
            </div>
          </div>

          <div className="bg-[#111722] border border-[#1E2736] rounded-md p-3">
            <div className="text-[12px] font-semibold text-[#F0F6FC] mb-2">
              Active Symptoms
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
                PHYSICIAN SUBJECTIVE ESTIMATION LAB
              </div>
              <div className="text-[11px] text-[#8B949E]">
                Subjective Clinician Intuition vs. Formal Bayesian Inference
              </div>
            </div>

            <p className="text-[12px] text-center font-medium text-[#E6EDF3] px-2 mb-5">
              What is your clinical probability estimate for Pneumonia based on this
              scan &amp; symptoms?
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
                value={humanEstimatePct}
                onChange={(e) => {
                  const val = Number(e.target.value);
                  setHumanEstimatePct(val);
                }}
                className="w-full h-2 bg-[#1E2736] accent-[#38BDF8] rounded-lg cursor-pointer"
              />
            </div>

            <div className="text-center mb-4">
              <div className="text-[12px] font-semibold text-[#F0F6FC] tabular-nums">
                Clinician Estimate: {humanEstimatePct}%
              </div>
              <div className="text-[11px] text-[#8B949E] tabular-nums mt-0.5">
                Based on baseline scan prior {(effectivePrior * 100).toFixed(1)}% +
                active clinical findings.
              </div>
            </div>

            <button
              type="button"
              disabled={evaluating}
              onClick={() => runEvaluation(effectivePrior, humanEstimatePct)}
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
                    HUMAN ESTIMATE:
                  </div>
                  <div className="font-mono text-2xl font-bold text-[#38BDF8] mt-1 tabular-nums">
                    {(evaluation.human_probability * 100).toFixed(1)}%
                  </div>
                </div>

                <div>
                  <div className="text-[10px] font-mono text-[#8B949E] uppercase">
                    BAYESIAN POSTERIOR:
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

        {/* COLUMN 3: Cognitive Calibration Metrics & Bell Curve */}
        <section className="col-span-4 bg-[#0E131D] border border-[#1E2736] rounded-md p-4 flex flex-col justify-between overflow-y-auto">
          <div>
            <div className="text-[11px] font-mono font-semibold uppercase tracking-wider text-[#F0F6FC] pb-2.5 mb-3 border-b border-[#1E2736]">
              COGNITIVE CALIBRATION METRICS
            </div>

            {/* SVG Bell Curve vs Exact Bayesian Ground Truth */}
            <div className="bg-[#090D14] border border-[#1E2736] rounded-md p-3 mb-3">
              <svg
                viewBox="0 0 280 132"
                className="w-full h-36 overflow-visible"
                aria-label="Cohort Calibration Graph"
              >
                <defs>
                  <linearGradient id="bellFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor="#38BDF8" stopOpacity="0.35" />
                    <stop offset="100%" stopColor="#38BDF8" stopOpacity="0.02" />
                  </linearGradient>
                </defs>

                {/* Grid baselines */}
                <line
                  x1="0"
                  y1={bellCurvePoints.baseY}
                  x2="280"
                  y2={bellCurvePoints.baseY}
                  stroke="#263244"
                  strokeWidth="1"
                />

                {/* Bell curve area & stroke */}
                <path d={bellCurvePoints.areaPath} fill="url(#bellFill)" />
                <path
                  d={bellCurvePoints.linePath}
                  fill="none"
                  stroke="#38BDF8"
                  strokeWidth="2"
                />

                {/* Human Estimate dashed vertical line */}
                <line
                  x1={bellCurvePoints.humanX}
                  y1="14"
                  x2={bellCurvePoints.humanX}
                  y2={bellCurvePoints.baseY}
                  stroke="#8B949E"
                  strokeWidth="1.2"
                  strokeDasharray="3,3"
                />
                <text
                  x={Math.max(40, Math.min(230, bellCurvePoints.humanX - 6))}
                  y="11"
                  textAnchor="end"
                  fill="#38BDF8"
                  fontSize="8.5"
                  fontFamily="Inter"
                >
                  Human Estimate ({humanPct.toFixed(0)}%)
                </text>

                {/* Exact Bayesian Ground Truth solid green vertical line */}
                <line
                  x1={bellCurvePoints.bayesX}
                  y1="14"
                  x2={bellCurvePoints.bayesX}
                  y2={bellCurvePoints.baseY}
                  stroke="#3FB950"
                  strokeWidth="1.75"
                />
                <text
                  x={Math.min(275, Math.max(50, bellCurvePoints.bayesX + 5))}
                  y="19"
                  textAnchor="start"
                  fill="#3FB950"
                  fontSize="8.5"
                  fontFamily="Inter"
                >
                  Exact Bayesian: {bayesPct.toFixed(1)}%
                </text>

                {/* X-axis tick labels */}
                {[40, 50, 60, 70, 80, 90, 100].map((tick) => {
                  const tx = ((tick - 35) / 65) * 280;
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
                  y="130"
                  textAnchor="middle"
                  fill="#8B949E"
                  fontSize="8.5"
                  fontFamily="Inter"
                >
                  Probability Calibration Distribution
                </text>
              </svg>
            </div>

            {/* Why Does This Discrepancy Occur + Formula Box */}
            <div className="bg-[#111722] border border-[#1E2736] rounded-md p-3 mb-3">
              <div className="text-[12px] font-semibold text-[#F0F6FC] mb-1">
                Why Does This Discrepancy Occur?
              </div>
              <p className="text-[11px] text-[#8B949E] leading-relaxed mb-2">
                Humans naturally average or add risk factors intuitively, whereas
                Bayes&apos; Theorem multiplies conditional likelihood ratios
                sequentially:
              </p>
              <div className="bg-[#090D14] border border-[#1E2736] rounded px-3 py-2 font-mono text-[11px] text-center text-[#E6EDF3] mb-2">
                P(H|E) = [ P(H) · LR ] / [ P(H) · LR + (1 − P(H)) ]
              </div>
              <div className="text-[11px] font-mono text-[#C9D1D9] tabular-nums">
                Cumulative Likelihood Ratio (LR_joint):{" "}
                <strong className="text-[#38BDF8]">{jointLr.toFixed(2)}</strong>
              </div>
            </div>
          </div>

          {/* Interactive Dual-Point Calibration Gauge */}
          <div>
            <div className="text-[12px] font-semibold text-[#F0F6FC] mb-2">
              Interactive Calibration Gauge
            </div>

            <div className="bg-[#090D14] border border-[#1E2736] rounded-md p-3">
              <div className="relative pt-5 pb-7">
                <div className="w-full h-2.5 rounded-full bg-[#162238] border border-[#263244] relative">
                  {/* Highlighted discrepancy segment between Human and Bayes */}
                  <div
                    className="absolute top-0 bottom-0 bg-[#38BDF8]/40 rounded-full"
                    style={{
                      left: `${Math.min(humanPct, bayesPct)}%`,
                      width: `${Math.abs(bayesPct - humanPct)}%`,
                    }}
                  />
                </div>

                {/* Human Marker */}
                <div
                  className="absolute top-[17px] -translate-x-1/2 flex flex-col items-center"
                  style={{ left: `${humanPct}%` }}
                >
                  <span className="absolute -top-5 text-[9px] font-mono text-[#38BDF8] whitespace-nowrap tabular-nums">
                    Human ({humanPct.toFixed(0)}%)
                  </span>
                  <div className="w-3.5 h-3.5 rounded-full bg-[#2563EB] border-2 border-[#F0F6FC]" />
                </div>

                {/* Bayes Marker */}
                <div
                  className="absolute top-[17px] -translate-x-1/2 flex flex-col items-center"
                  style={{ left: `${bayesPct}%` }}
                >
                  <span className="absolute -top-5 text-[9px] font-mono text-[#3FB950] whitespace-nowrap tabular-nums">
                    Bayes ({bayesPct.toFixed(1)}%)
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
