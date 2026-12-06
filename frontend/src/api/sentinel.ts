import type {
  AppStatus,
  IncidentExplanation,
  KnowledgeResult,
  SecurityAlert,
} from "../types";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, init);
  const body = await response.json().catch(() => ({}));

  if (!response.ok) {
    const message =
      typeof body.detail === "string"
        ? body.detail
        : `Request failed (${response.status})`;
    throw new Error(message);
  }

  return body as T;
}

export const sentinelApi = {
  getStatus: () => request<AppStatus>("/api/v1/status"),

  getAlerts: () =>
    request<{ count: number; alerts: SecurityAlert[] }>("/api/v1/alerts"),

  uploadLogs: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Record<string, unknown>>("/api/v1/logs/ingest", {
      method: "POST",
      body: form,
    });
  },

  trainAnomalyModel: () =>
    request<Record<string, unknown>>("/api/v1/anomalies/train", {
      method: "POST",
    }),

  detectAnomalies: () =>
    request<{ events_analyzed: number; anomaly_count: number; anomalies: Record<string, unknown>[] }>(
      "/api/v1/anomalies/detect",
      { method: "POST" },
    ),

  explainAlert: (index: number) =>
    request<{ alert_index: number; explanation: IncidentExplanation }>(
      `/api/v1/alerts/${index}/explain`,
      { method: "POST" },
    ),

  uploadKnowledge: async (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<Record<string, unknown>>("/api/v1/knowledge/documents", {
      method: "POST",
      body: form,
    });
  },

  searchKnowledge: (query: string, topK = 5) =>
    request<{ query: string; result_count: number; results: KnowledgeResult[] }>(
      "/api/v1/knowledge/search",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, top_k: topK }),
      },
    ),
};