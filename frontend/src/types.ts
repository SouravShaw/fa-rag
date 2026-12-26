export interface ProvenanceBadge {
  id: string;
  label: string;
  tone: string;
}

export interface ClarifyOption {
  label: string;
  value?: string;
  company_id?: string;
}

export interface ChartPoint {
  period: string;
  period_end?: string;
  period_type?: string;
  period_months?: number;
  value: number;
}

export interface RegimeBreak {
  date: string;
  category: string;
  title: string;
}

export interface ChartSeries {
  company_id: string;
  metric: string;
  unit?: string;
  points: ChartPoint[];
  regime_breaks: RegimeBreak[];
}

export interface VerificationSummary {
  passed: boolean;
  stripped_count: number;
  reasons: string[];
  unverified_quotes: string[];
  temporal_leak_detected: boolean;
  causal_nli_flags: number;
  verifier_regen_count: number;
}

export interface AuditFact {
  alias: string;
  canonical_key: string;
  source: string;
  company_id: string;
  metric: string;
  period: string;
  basis: string;
  formatted: string;
  status: string;
  status_tag?: string | null;
  source_doc_id?: string | null;
  available_from?: string | null;
}

export interface AuditDelta {
  alias: string;
  label: string;
  direction: "up" | "down" | "flat";
  formatted: string;
  comparison_basis?: string | null;
}

export interface AuditPassage {
  chunk_id: string;
  doc_id: string;
  collection: string;
  source_name: string;
  doc_type: string;
  company_id?: string | null;
  title?: string | null;
  section?: string | null;
  canonical_tag?: string | null;
  speaker?: string | null;
  speaker_role?: string | null;
  page_start?: number | null;
  page_end?: number | null;
  chapter_no?: number | null;
  published_on?: string | null;
  text_origin: string;
  trust_tier: string;
  url?: string | null;
  rerank_score?: number | null;
  excerpt: string;
}

export interface AuditPayload {
  facts: AuditFact[];
  deltas: AuditDelta[];
  blocked_notices: string[];
  methodology_warnings: string[];
  coverage_gaps: Record<string, string>;
  tool_calls: Array<Record<string, unknown>>;
  node_timings: Record<string, number>;
  usage_telemetry: Record<string, unknown>;
  rerank_ms: number;
  rerank_top_score?: number | null;
  grader_outcome?: string | null;
  grader_retries: number;
  passages: AuditPassage[];
}

export interface StreamedSection {
  section_no: number;
  section_id: string;
  title: string;
  stance: string;
  coverage_gated_s0: boolean;
  degraded_sql_fallback: boolean;
  rendered_markdown: string;
  elapsed_ms?: number;
}

export interface SavedReportSummary {
  report_id: string;
  company_id: string;
  company_name?: string;
  analysis_archetype?: string;
  basis?: string;
  as_of_date: string;
  data_version: string;
  created_at?: string;
  qglp_scorecard?: Record<string, string>;
  explicit_cache_used?: boolean;
  explicit_cache_hit_rate?: number;
  final_markdown?: string;
  sections?: StreamedSection[];
}

export interface TurnResult {
  thread_id: string;
  turn_no: number;
  lane: string;
  as_of_date: string;
  data_version: string;
  active_company?: string | null;
  compare_with: string[];
  basis: string;
  grounding_state: string;
  intake_degraded: boolean;
  escalated_from_fast_path: boolean;
  deadline_hit: boolean;
  error_code?: string | null;
  elapsed_ms?: number | null;
  final_response: string;
  badges: ProvenanceBadge[];
  allowed_urls: string[];
  tables: string[];
  charts: ChartSeries[];
  clarification: {
    pending: boolean;
    prompt?: string | null;
    options: ClarifyOption[];
    clarify_count: number;
  };
  verification?: VerificationSummary | null;
  audit: AuditPayload;
  saved_report?: SavedReportSummary | null;
}

export interface CompanyCatalogItem {
  company_id: string;
  name: string;
  nse_symbol: string;
  sector: string;
  industry: string;
  company_type: string;
  taxonomy_type: string;
  analysis_archetype: string;
  default_basis: string;
  has_listed_subsidiaries: boolean;
  has_nbfc_subsidiary: boolean;
  status: string;
  coverage: Record<string, string>;
}

export interface HealthInfo {
  status: string;
  version: string;
  data_version: string;
  loaded_at: string;
  total_companies: number;
  active_nifty50: number;
  reranker_provider: string;
  gemini_configured: boolean;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  text: string;
  streaming?: boolean;
  progressSteps?: Array<{ node: string; message: string; elapsed_ms: number }>;
  streamedSections?: StreamedSection[];
  streamedSentences?: string[];
  result?: TurnResult;
  error?: string;
}
