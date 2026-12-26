import type {
  CompanyCatalogItem,
  HealthInfo,
  SavedReportSummary,
  StreamedSection,
  TurnResult,
} from "./types";

export interface StreamHandlers {
  onProgress?: (ev: { node: string; lane?: string; message: string; elapsed_ms: number }) => void;
  onSection?: (sec: StreamedSection) => void;
  onSentence?: (ev: { index: number; text: string }) => void;
  onComplete?: (result: TurnResult) => void;
  onError?: (err: string) => void;
}

function buildAuthHeaders(extra?: Record<string, string>): Record<string, string> {
  const headers: Record<string, string> = { ...(extra ?? {}) };
  const envToken = (import.meta as unknown as { env?: Record<string, string> }).env?.VITE_FA_RAG_API_TOKEN;
  const storedToken =
    typeof window !== "undefined" ? window.localStorage?.getItem("fa_rag_api_token") : null;
  const token = (envToken || storedToken || "").trim();
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

export async function fetchHealth(): Promise<HealthInfo> {
  const res = await fetch("/api/health", { headers: buildAuthHeaders() });
  if (!res.ok) throw new Error(`Health check failed (${res.status})`);
  return res.json();
}

export async function fetchCompanies(search = ""): Promise<CompanyCatalogItem[]> {
  const params = new URLSearchParams();
  if (search.trim()) params.set("search", search.trim());
  const res = await fetch(`/api/companies?${params.toString()}`, { headers: buildAuthHeaders() });
  if (!res.ok) throw new Error(`Failed to fetch companies (${res.status})`);
  const data = await res.json();
  return data.companies ?? [];
}

export async function fetchSavedReports(): Promise<SavedReportSummary[]> {
  const res = await fetch("/api/reports?limit=30", { headers: buildAuthHeaders() });
  if (!res.ok) throw new Error(`Failed to fetch reports (${res.status})`);
  const data = await res.json();
  return data.reports ?? [];
}

export async function fetchSavedReportById(reportId: string): Promise<SavedReportSummary> {
  const res = await fetch(`/api/reports/${encodeURIComponent(reportId)}`, {
    headers: buildAuthHeaders(),
  });
  if (!res.ok) throw new Error(`Failed to load report (${res.status})`);
  return res.json();
}

export async function fetchTraces(): Promise<{
  count: number;
  alerts: { total_traces: number; alerts: string[]; metrics: Record<string, unknown> };
  traces: Array<Record<string, unknown>>;
}> {
  const res = await fetch("/api/traces?limit=50", { headers: buildAuthHeaders() });
  if (!res.ok) throw new Error(`Failed to fetch traces (${res.status})`);
  return res.json();
}

async function consumeSseResponse(res: Response, handlers: StreamHandlers): Promise<void> {
  if (!res.ok || !res.body) {
    throw new Error(`Streaming request failed (${res.status})`);
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  const dispatchBlock = (block: string) => {
    const trimmed = block.trim();
    if (!trimmed) return;
    let eventName = "message";
    const dataLines: string[] = [];
    for (const line of trimmed.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trim());
      }
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join("\n"));
    if (eventName === "progress") handlers.onProgress?.(payload);
    else if (eventName === "section") handlers.onSection?.(payload);
    else if (eventName === "sentence") handlers.onSentence?.(payload);
    else if (eventName === "complete") handlers.onComplete?.(payload);
    else if (eventName === "error") handlers.onError?.(payload.message ?? "Unknown stream error");
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      dispatchBlock(part);
    }
  }
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
}

export async function streamChatTurn(
  params: { query: string; thread_id: string; as_of_date?: string; stateless?: boolean },
  handlers: StreamHandlers,
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: buildAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      query: params.query,
      thread_id: params.thread_id,
      as_of_date: params.as_of_date || null,
      stateless: params.stateless ?? false,
    }),
  });
  await consumeSseResponse(res, handlers);
}

export async function streamReportDag(
  params: { company_id: string; as_of_date?: string; thread_id?: string },
  handlers: StreamHandlers,
): Promise<void> {
  const res = await fetch(`/api/reports/${encodeURIComponent(params.company_id)}/stream`, {
    method: "POST",
    headers: buildAuthHeaders({ "Content-Type": "application/json" }),
    body: JSON.stringify({
      as_of_date: params.as_of_date || null,
      thread_id: params.thread_id || null,
      stateless: true,
    }),
  });
  await consumeSseResponse(res, handlers);
}
