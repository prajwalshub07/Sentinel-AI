export interface AppStatus {
  application: string;
  status: string;
  events_in_memory: number;
  alerts_in_memory: number;
  knowledge_documents: number;
  knowledge_chunks: number;
  anomaly_model_trained: boolean;
}

export interface SecurityAlert {
  type?: string;
  severity?: string;
  source_ip?: string;
  failed_attempts?: number;
  threshold?: number;
  window_seconds?: number;
  targeted_usernames?: string[];
  first_seen?: string;
  last_seen?: string;
  message?: string;
  [key: string]: unknown;
}

export interface KnowledgeResult {
  source?: string;
  text?: string;
  content?: string;
  score?: number;
  chunk_id?: string;
  metadata?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface IncidentExplanation {
  summary?: string;
  likely_cause?: string;
  potential_impact?: string;
  severity?: string;
  confidence?: number;
  evidence?: string[];
  recommended_actions?: string[];
  limitations?: string[];
  model?: string;
}

export interface ApiError {
  detail?: string;
  message?: string;
}