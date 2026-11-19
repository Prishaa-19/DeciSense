/**
 * The parts of the API's response models the web app reads.
 * Source of truth: src/decisense/contracts/*.py (Pydantic).
 */

export type ColumnProfile = {
  name: string;
  original_name: string;
  kind: "numeric" | "categorical" | "datetime" | "boolean" | "text";
  role: "measure" | "dimension" | "date" | "identifier" | "other";
  dtype: string;
  non_null_count: number;
  missing_count: number;
  missing_pct: number;
  unique_count: number;
  numeric: { min: number; max: number; mean: number; median: number; sum: number } | null;
  top_values: { value: string; count: number; share: number }[];
  date_min: string | null;
  date_max: string | null;
};

export type MetricDefinition = {
  name: string;
  label: string;
  kind: string;
  unit: string;
  additive: boolean;
  description: string;
};

export type DatasetProfile = {
  row_count: number;
  column_count: number;
  duplicate_row_count: number;
  columns: ColumnProfile[];
  primary_date_column: string | null;
  date_range: { column: string; start: string; end: string; distinct_days: number; inferred_grain: string } | null;
  measures: string[];
  dimensions: string[];
  identifiers: string[];
  metrics: MetricDefinition[];
  semantic: Record<string, string>;
  warnings: string[];
};

export type Transformation = { step: string; column: string | null; detail: string };

export type DatasetMeta = {
  id: string;
  name: string;
  filename: string;
  file_type: "csv" | "xlsx";
  size_bytes: number;
  content_hash: string;
  is_synthetic: boolean;
  created_at: string;
  transformations: Transformation[];
  profile: DatasetProfile;
};

export type DatasetSummary = {
  id: string;
  name: string;
  filename: string;
  file_type: string;
  size_bytes: number;
  row_count: number;
  column_count: number;
  is_synthetic: boolean;
  created_at: string;
};

export type Session = {
  id: string;
  title: string;
  dataset_id: string;
  dataset_name: string;
  created_at: string;
  analysis_count: number;
  last_question: string | null;
};

export type AnalysisStatus = "queued" | "running" | "completed" | "failed" | "cancelled";
export type Outcome = "answered" | "partial" | "insufficient_data" | "unsupported";
export type ClaimType = "fact" | "inference" | "forecast" | "assumption" | "recommendation";

export type AnalysisSummary = {
  id: string;
  session_id: string;
  question: string;
  status: AnalysisStatus;
  outcome: Outcome | null;
  confidence: number | null;
  created_at: string;
  duration_ms: number | null;
};

export type Finding = {
  id: string;
  type: ClaimType;
  statement: string;
  evidence_ids: string[];
  derived_from: string[];
  importance: number;
  topic: string;
  caveats: string[];
};

export type ImpactEstimate = {
  scenario: string;
  value: number;
  unit: string;
  formula: string;
  inputs: Record<string, number>;
};

export type Recommendation = {
  id: string;
  priority: number;
  action: string;
  reason: string;
  finding_ids: string[];
  evidence_ids: string[];
  expected_impact: string;
  impact: ImpactEstimate | null;
  assumptions: string[];
  risk: string;
  monitor: string[];
  confidence: number;
  rule: string;
  authored_by: "rules" | "llm";
};

export type ConfidenceFactor = { name: string; score: number; weight: number; explanation: string };
export type Confidence = {
  score: number;
  level: "low" | "moderate" | "high";
  factors: ConfidenceFactor[];
  summary: string;
};

export type ChartSeries = { key: string; label: string; role: string };
export type ChartSpec = {
  id: string;
  type: "line" | "bar" | "stacked_bar" | "waterfall" | "scatter" | "forecast" | "contribution";
  title: string;
  subtitle: string | null;
  x_key: string;
  series: ChartSeries[];
  data: Record<string, string | number | null>[];
  unit: string;
  evidence_id: string;
};

export type AnalysisResult = {
  outcome: Outcome;
  executive_answer: string;
  answer_authored_by: "rules" | "llm";
  findings: Finding[];
  recommendations: Recommendation[];
  charts: ChartSpec[];
  assumptions: string[];
  limitations: string[];
  confidence: Confidence | null;
};

export type PlanTask = {
  id: string;
  title: string;
  agent: string;
  tool: string;
  arguments: Record<string, unknown>;
  rationale: string;
  required: boolean;
  origin: "plan" | "critic_followup";
};

export type TraceEvent = {
  seq: number;
  timestamp: string;
  agent: string;
  kind: string;
  title: string;
  status: "ok" | "error" | "info";
  duration_ms: number | null;
  detail: Record<string, unknown>;
};

export type ProgressStep = {
  key: string;
  label: string;
  status: "pending" | "running" | "done" | "failed" | "skipped";
};

export type Critique = {
  iteration: number;
  passed: boolean;
  score: number;
  issues: { code: string; severity: string; message: string; source: string }[];
};

export type AnalysisRecord = {
  id: string;
  session_id: string;
  dataset_id: string;
  question: string;
  status: AnalysisStatus;
  progress: ProgressStep[];
  plan: {
    question: string;
    intent: { category: string; is_causal_question: boolean; missing_concepts: string[] };
    tasks: PlanTask[];
    planner: "llm" | "rules";
    notes: string[];
  } | null;
  critiques: Critique[];
  result: AnalysisResult | null;
  trace: TraceEvent[];
  metadata: {
    app_version: string;
    llm_provider: string;
    llm_model: string | null;
    llm_models_used: string[];
    tool_versions: Record<string, string>;
    dataset_versions: Record<string, string>;
    tool_transport: string;
    llm_input_tokens: number;
    llm_output_tokens: number;
  } | null;
  error: string | null;
  created_at: string;
  duration_ms: number | null;
};

export type Provenance = {
  tool: string;
  tool_version: string;
  dataset_id: string;
  dataset_version: string;
  input: Record<string, unknown>;
  queries: string[];
  executed_at: string;
  duration_ms: number;
};

export type Evidence = {
  id: string;
  type: string;
  title: string;
  summary: string;
  data: Record<string, unknown>;
  task_id: string | null;
  provenance: Provenance | null;
};

export type ExplanationStep = {
  kind: "recommendation" | "finding" | "evidence" | "tool_call" | "dataset";
  id: string;
  label: string;
  detail: Record<string, unknown>;
};

export type Explanation = { recommendation_id: string; action: string; chains: ExplanationStep[][] };

export type ApiErrorBody = { error: { code: string; message: string; details: Record<string, unknown> } };
