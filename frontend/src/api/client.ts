import type {
  AnalyzeResponse,
  BayesUpdateResponse,
  BiasEvaluateResponse,
  EvidenceState,
  HealthResponse,
  SamplesListResponse,
} from "../types/diagnosis";

const API_BASE =
  (import.meta.env.VITE_API_BASE_URL as string | undefined)?.replace(/\/$/, "") ?? "";

async function handleJsonResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const errBody = await res.json();
      if (errBody && typeof errBody.detail === "string") {
        detail = errBody.detail;
      }
    } catch {
      // keep fallback HTTP status
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/v1/health`);
  return handleJsonResponse<HealthResponse>(res);
}

export async function fetchSamples(): Promise<SamplesListResponse> {
  const res = await fetch(`${API_BASE}/api/v1/samples`);
  return handleJsonResponse<SamplesListResponse>(res);
}

export async function analyzeUploadedFile(file: File): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const res = await fetch(`${API_BASE}/api/v1/analyze`, {
    method: "POST",
    body: formData,
  });
  return handleJsonResponse<AnalyzeResponse>(res);
}

export async function analyzeSampleById(sampleId: string): Promise<AnalyzeResponse> {
  const res = await fetch(
    `${API_BASE}/api/v1/samples/${encodeURIComponent(sampleId)}/analyze`,
    {
      method: "POST",
    }
  );
  return handleJsonResponse<AnalyzeResponse>(res);
}

export async function updateBayesianPosterior(
  pHGivenE0: number,
  evidenceStates: Record<string, EvidenceState>
): Promise<BayesUpdateResponse> {
  const res = await fetch(`${API_BASE}/api/v1/bayes/update`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      p_h_given_e0: pHGivenE0,
      prior: pHGivenE0,
      evidence_states: evidenceStates,
    }),
  });
  return handleJsonResponse<BayesUpdateResponse>(res);
}

export async function evaluateCognitiveBias(
  pHGivenE0: number,
  evidenceStates: Record<string, EvidenceState>,
  humanProbability: number
): Promise<BiasEvaluateResponse> {
  const res = await fetch(`${API_BASE}/api/v1/bias/evaluate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      p_h_given_e0: pHGivenE0,
      prior: pHGivenE0,
      evidence_states: evidenceStates,
      human_probability: humanProbability,
    }),
  });
  return handleJsonResponse<BiasEvaluateResponse>(res);
}
