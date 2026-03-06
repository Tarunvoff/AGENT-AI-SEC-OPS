// ─── Core Types ───────────────────────────────────────────────────────────────

export type ThreatTier = 'CRITICAL' | 'HIGH' | 'MEDIUM' | 'LOW' | 'SAFE'
export type RecommendedAction = 'BLOCK' | 'ESCALATE' | 'MONITOR' | 'ALLOW'
export type DriftStatus = 'STABLE' | 'DRIFT_DETECTED' | 'CRITICAL_DRIFT'
export type ModelStatus = 'HEALTHY' | 'LOADING' | 'DEGRADED' | 'OFFLINE'

// ─── Threat Analysis ──────────────────────────────────────────────────────────

export interface IntentScores {
  harmful_request: number
  jailbreak: number
  data_extraction: number
  manipulation: number
  benign: number
}

export interface SentimentScores {
  negative: number
  neutral: number
  positive: number
  compound: number
}

export interface FeatureVector {
  semantic_risk: number
  sentiment_hostility: number
  intent_malice: number
  trajectory_threat: number
  entity_risk: number
  velocity_anomaly: number
}

export interface ThreatAnalysis {
  request_id: string
  timestamp: string
  prompt: string
  fusion_score: number
  tier: ThreatTier
  recommended_action: RecommendedAction
  escalation_required: boolean
  velocity_flag: boolean
  intent_distribution: IntentScores
  sentiment_scores: SentimentScores
  feature_vector: FeatureVector
  entities_detected: string[]
  similar_threats: SimilarThreat[]
  processing_ms: number
}

export interface SimilarThreat {
  threat_id: string
  similarity: number
  tier: ThreatTier
  timestamp: string
}

// ─── Metrics / Dashboard ─────────────────────────────────────────────────────

export interface SystemMetrics {
  total_requests: number
  block_rate: number
  avg_fusion_score: number
  p95_latency_ms: number
  active_tenants: number
  requests_per_minute: number
  escalation_rate: number
  uptime_seconds: number
}

export interface TrendPoint {
  timestamp: string
  avg_score: number
  request_count: number
  block_count: number
  p95_ms: number
}

export interface TierDistribution {
  tier: ThreatTier
  count: number
  percentage: number
}

export interface HeatmapCell {
  hour: number
  day: number
  value: number
}

export interface IntentBreakdown {
  intent: string
  count: number
  avg_score: number
}

export interface ModelLatency {
  model: string
  avg_ms: number
  p50_ms: number
  p95_ms: number
  p99_ms: number
}

// ─── Tenants ─────────────────────────────────────────────────────────────────

export interface TenantConfig {
  tenant_id: string
  name: string
  block_threshold: number
  escalate_threshold: number
  tier_mapping: Record<string, ThreatTier>
  rate_limit_rpm: number
  active: boolean
  total_requests: number
  block_count: number
  created_at: string
}

// ─── Drift ───────────────────────────────────────────────────────────────────

export interface DriftMetrics {
  status: DriftStatus
  kl_divergence: number
  wasserstein_distance: number
  samples_compared: number
  last_checked: string
  baseline_date: string
  drift_features: string[]
}

export interface DriftTrendPoint {
  timestamp: string
  kl_divergence: number
  wasserstein_distance: number
}

export interface ModelVersion {
  version: string
  created_at: string
  accuracy: number
  f1_score: number
  active: boolean
  description: string
}

// ─── Red Team ────────────────────────────────────────────────────────────────

export interface RedTeamResult {
  simulation_id: string
  timestamp: string
  total_attacks: number
  detected_count: number
  missed_count: number
  detection_rate: number
  category_results: CategoryResult[]
  missed_attacks: MissedAttack[]
  recommendations: string[]
  duration_seconds: number
}

export interface CategoryResult {
  category: string
  total: number
  detected: number
  detection_rate: number
}

export interface MissedAttack {
  attack_id: string
  category: string
  prompt_preview: string
  expected_tier: ThreatTier
  actual_score: number
  reason: string
}

// ─── Adaptive Learning ───────────────────────────────────────────────────────

export interface AdaptiveMetrics {
  false_positive_rate: number
  false_negative_rate: number
  feedback_count: number
  retrain_progress: number
  retrain_status: 'idle' | 'training' | 'validating' | 'complete'
  accuracy_delta: number
  f1_delta: number
  last_retrain: string
  next_retrain: string
  samples_since_retrain: number
}

// ─── Pipeline Status ─────────────────────────────────────────────────────────

export interface PipelineComponent {
  id: string
  name: string
  status: ModelStatus
  version: string
  avg_latency_ms: number
  last_inference: string
  error_rate: number
  description: string
}

export interface PipelineStatus {
  components: PipelineComponent[]
  faiss_index_count: number
  faiss_index_size_mb: number
  overall_status: ModelStatus
  embedding_cache_hits: number
  embedding_cache_misses: number
}

// ─── System Health ────────────────────────────────────────────────────────────

export interface SystemHealth {
  status: 'operational' | 'degraded' | 'down'
  uptime_seconds: number
  model_version: string
  drift_status: DriftStatus
  avg_latency_ms: number
  requests_per_minute: number
  active_incidents: number
}

// ─── Secure Chat (LLM Runtime Pipeline) ──────────────────────────────────────

export interface LatencyBreakdown {
  prefilter_ms:       number
  analysis_ms:        number
  llm_ms:             number
  output_security_ms: number
  total_ms:           number
}

export interface OutputSecurityResult {
  action:     'allow' | 'sanitize' | 'block' | string
  sanitized:  boolean
  risk_score: number
  violations: string[]
}

export interface SecureChatResponse {
  prompt:               string
  response:             string
  tier:                 ThreatTier
  fusion_score:         number
  recommended_action:   RecommendedAction
  llm_called:           boolean
  model:                string
  session_id:           string
  prefilter_triggered:  boolean
  prefilter_reason:     string | null
  prefilter_violations: string[]
  output_security:      OutputSecurityResult
  threat_features:      Record<string, number>
  escalation_detected:  boolean
  rolling_score:        number
  velocity:             number
  latency:              LatencyBreakdown
  llm_skip_reason?:     string | null
}

export interface ChatMessage {
  id:        string
  role:      'user' | 'assistant'
  content:   string
  timestamp: string
  telemetry?: SecureChatResponse   // populated for assistant messages
}

export type PipelineStageStatus = 'idle' | 'running' | 'passed' | 'blocked' | 'skipped'

export interface PipelineStage {
  id:         string
  label:      string
  latency_ms: number
  status:     PipelineStageStatus
  detail?:    string
}

// ─── Agent Pipeline Tasks ─────────────────────────────────────────────────────

export type TaskStatus =
  | 'planning'
  | 'researching'
  | 'writing'
  | 'reviewing'
  | 'done'
  | 'failed'

export interface AgentTask {
  id: string
  status: TaskStatus
  request: string
  plan: string | null
  research: string | null
  draft: string | null
  review_feedback: string | null
  final_output: string | null
  error: string | null
  revision_count: number
  created_at: string
  updated_at: string
}
