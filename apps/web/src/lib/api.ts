import type {
  AnalysisRecord,
  AnalysisSummary,
  ApiErrorBody,
  DatasetMeta,
  DatasetSummary,
  Evidence,
  Explanation,
  Finding,
  Session,
} from "./types";

const BASE = "/api/v1";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly code: string,
    readonly status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, { cache: "no-store", ...init });
  if (response.status === 204) return undefined as T;
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const error = (body as ApiErrorBody | null)?.error;
    throw new ApiError(error?.message ?? `Request failed (${response.status}).`, error?.code ?? "http_error", response.status);
  }
  return body as T;
}

function json(method: string, body: unknown): RequestInit {
  return { method, headers: { "content-type": "application/json" }, body: JSON.stringify(body) };
}

export const api = {
  health: () => request<{ status: string; version: string; llm_provider: string; tool_transport: string; tools: number }>("/health"),

  listDatasets: () => request<{ datasets: DatasetSummary[] }>("/datasets").then((r) => r.datasets),
  getDataset: (id: string) => request<{ dataset: DatasetMeta }>(`/datasets/${id}`).then((r) => r.dataset),
  uploadDataset: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ dataset: DatasetMeta }>("/datasets", { method: "POST", body: form }).then((r) => r.dataset);
  },
  loadSample: () => request<{ dataset: DatasetMeta }>("/datasets/sample", json("POST", { name: "retail" })).then((r) => r.dataset),
  deleteDataset: (id: string) => request<void>(`/datasets/${id}`, { method: "DELETE" }),

  listSessions: () => request<{ sessions: Session[] }>("/sessions").then((r) => r.sessions),
  getSession: (id: string) => request<Session>(`/sessions/${id}`),
  createSession: (datasetId: string) => request<Session>("/sessions", json("POST", { dataset_id: datasetId })),
  listAnalyses: (sessionId: string) =>
    request<{ analyses: AnalysisSummary[] }>(`/sessions/${sessionId}/analyses`).then((r) => r.analyses),
  ask: (sessionId: string, question: string) =>
    request<{ analysis_id: string }>(`/sessions/${sessionId}/questions`, json("POST", { question })),

  getAnalysis: (id: string) => request<{ analysis: AnalysisRecord }>(`/analyses/${id}`).then((r) => r.analysis),
  getEvidence: (id: string) => request<{ evidence: Evidence[]; findings: Finding[] }>(`/analyses/${id}/evidence`),
  explain: (analysisId: string, recommendationId: string) =>
    request<Explanation>(`/analyses/${analysisId}/explain/${recommendationId}`),
  cancel: (id: string) => request<{ analysis: AnalysisRecord }>(`/analyses/${id}/cancel`, { method: "POST" }),
};

export function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}
