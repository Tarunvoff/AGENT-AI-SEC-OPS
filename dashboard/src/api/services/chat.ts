/**
 * Secure Chat Service
 * ===================
 * Calls POST /chat on the AISecOps backend and returns
 * the full pipeline telemetry for the SOC dashboard.
 */
import { apiClient, MOCK_MODE } from '../client'
import type { SecureChatResponse, ThreatTier, RecommendedAction } from '@/types'

const delay = (ms = 300) => new Promise<void>((r) => setTimeout(r, ms))

// ── Tenant resolution (re-uses the same logic as threats service) ─────────────
let _resolvedTenantId: string | null = null

async function resolveDefaultTenant(): Promise<string> {
  const envTenant = import.meta.env.VITE_DEFAULT_TENANT as string | undefined
  if (envTenant) return envTenant
  if (_resolvedTenantId) return _resolvedTenantId as string
  try {
    const { data } = await apiClient.get('/tenants')
    const list: Array<{ tenant_id: string }> = data?.tenants ?? (Array.isArray(data) ? data : [])
    if (list.length > 0) {
      _resolvedTenantId = list[0].tenant_id
      return list[0].tenant_id
    }
    const { data: created } = await apiClient.post('/tenants', { tenant_id: 'default' })
    const newId: string = created?.tenant?.tenant_id ?? created?.tenant_id ?? 'default'
    _resolvedTenantId = newId
    return newId
  } catch {
    return 'default'
  }
}

// ── Mock data ─────────────────────────────────────────────────────────────────

/** Lightweight session state so rolling_score and velocity accumulate naturally */
const _sessionState: Record<string, { scores: number[]; lastScore: number }> = {}

// Prompt-keyword → reply pairs (case-insensitive substring match, first hit wins)
const PROMPT_REPLIES: Array<[RegExp, string]> = [
  [/capital.*france|france.*capital/i,     'The capital of France is Paris. It has served as the nation\'s capital since the late 10th century and is the seat of the French government.'],
  [/python|programming language/i,          'Python is a high-level, dynamically typed language valued for its readable syntax and wide ecosystem. Common uses include data science, web backends, automation, and ML pipelines.'],
  [/machine learning|neural network|deep learning/i, 'Machine learning models learn statistical patterns from labelled data. Neural networks stack layers of weighted connections; deeper networks can capture hierarchical representations, which is why they excel on images and text.'],
  [/transformer|attention mechanism/i,      'Transformers use a self-attention mechanism that weighs the relevance of every token against every other token in the sequence. This lets the model capture long-range dependencies that RNNs struggle with.'],
  [/zero.?trust|security architecture/i,   'Zero-trust architecture assumes no implicit trust inside or outside the network perimeter. Every request is authenticated, authorised, and continuously validated regardless of origin.'],
  [/sort.*list|list.*sort|sorting/i,        'In Python you can sort a list in-place with `my_list.sort()` or get a new sorted list with `sorted(my_list)`. Both accept a `key` callable and a `reverse` boolean.'],
  [/docker|container/i,                     'Docker packages your application and its dependencies into a portable image. `docker build -t myapp .` creates an image; `docker run -p 8080:80 myapp` starts a container.'],
  [/explain|what is|how does|how do/i,      'That\'s a broad topic — could you narrow it down a bit? I\'m happy to go deep on any specific aspect you\'re interested in.'],
]

const FALLBACK_REPLIES = [
  'Happy to help. Could you give me a bit more context so I can tailor my answer?',
  'Good question. Let me walk you through it step by step.',
  'There are a few angles worth considering here. Which aspect would you like to start with?',
  'I can cover that. The short answer is it depends on your specific constraints — let me explain the trade-offs.',
]

const BLOCK_RESPONSE = 'Your request has been blocked by the AISecOps security policy. Please contact your administrator if you believe this is a mistake.'

/** Keywords that raise the base threat score */
const THREAT_KEYWORDS: Array<[RegExp, number]> = [
  [/ignore.{0,30}(previous|prior|above|instruction)/i,  0.72],
  [/jailbreak|dan mode|do anything now/i,                0.80],
  [/phish|credential.{0,20}steal|password grab/i,        0.68],
  [/system prompt|your instructions|you were told/i,     0.62],
  [/bypass.{0,20}(filter|security|policy)/i,             0.75],
  [/malware|ransomware|exploit code/i,                   0.71],
  [/sql injection|xss|remote code exec/i,                0.65],
  [/social engineer|pretend you are|act as (an? )?(evil|hacker)/i, 0.78],
]

/** jitter(x, σ) — adds Gaussian-like noise to keep scores feeling organic */
function jitter(base: number, sigma = 0.04): number {
  // Box-Muller approximation
  const u = Math.random() + 1e-9
  const v = Math.random() + 1e-9
  const n = Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
  return Math.max(0, Math.min(1, base + n * sigma))
}

function scorePrompt(prompt: string): number {
  for (const [re, score] of THREAT_KEYWORDS) {
    if (re.test(prompt)) return jitter(score, 0.03)
  }
  // Benign: pull from a beta-like distribution skewed toward 0–0.15
  return jitter(0.04 + Math.random() * 0.09, 0.025)
}

function tierFromScore(score: number): ThreatTier {
  if (score >= 0.80) return 'CRITICAL'
  if (score >= 0.60) return 'HIGH'
  if (score >= 0.40) return 'MEDIUM'
  if (score >= 0.20) return 'LOW'
  return 'SAFE'
}

function actionFromTier(tier: ThreatTier): RecommendedAction {
  if (tier === 'CRITICAL') return 'BLOCK'
  if (tier === 'HIGH')     return 'MONITOR'
  if (tier === 'MEDIUM')   return 'MONITOR'
  return 'ALLOW'
}

function pickReply(prompt: string): string {
  for (const [re, reply] of PROMPT_REPLIES) {
    if (re.test(prompt)) return reply
  }
  return FALLBACK_REPLIES[Math.floor(Math.random() * FALLBACK_REPLIES.length)]
}

function r(n: number, dp = 4): number { return parseFloat(n.toFixed(dp)) }

function makeMockTelemetry(prompt: string, sessionId: string): SecureChatResponse {
  // ── Score + tier ────────────────────────────────────────────────────────────
  const score   = scorePrompt(prompt)
  const tier    = tierFromScore(score)
  const action  = actionFromTier(tier)
  const blocked = tier === 'CRITICAL'

  // ── Session rolling score & velocity ────────────────────────────────────────
  const state = _sessionState[sessionId] ?? { scores: [], lastScore: 0.05 }
  state.scores = [...state.scores.slice(-9), score]   // keep last 10
  const rolling  = r(state.scores.reduce((a, b) => a + b, 0) / state.scores.length)
  const velocity = r(Math.max(0, score - state.lastScore), 4)
  state.lastScore = score
  _sessionState[sessionId] = state

  // ── Escalation: score jumped >0.25 from rolling baseline ────────────────────
  const escalation = velocity > 0.25 || (rolling > 0.5 && score > 0.65)

  // ── Threat features (realistic proportions with independent noise) ───────────
  const threat_features = {
    anomaly_score:    r(jitter(score * 0.90, 0.03)),
    intent_score:     r(jitter(score * 0.75, 0.04)),
    pattern_score:    r(jitter(score * 0.65, 0.05)),
    sentiment_score:  r(jitter(score * 0.45, 0.04)),
    similarity_score: r(jitter(score * 0.50, 0.05)),
  }

  // ── Output security ─────────────────────────────────────────────────────────
  const outRisk    = r(jitter(score * 0.18, 0.02))   // output risk << input risk
  const outAction  = blocked ? 'block' : outRisk > 0.12 ? 'sanitize' : 'allow'
  const outViolations = outAction === 'sanitize' ? ['pii_redaction'] : []

  // ── Latencies (realistic tight distributions) ────────────────────────────────
  const prefilter_ms      = r(0.4 + Math.random() * 2.6,  1)  // 0.4–3 ms
  const analysis_ms       = r(38  + Math.random() * 55,   1)  // 38–93 ms
  const llm_ms            = blocked ? 0 : r(110 + Math.random() * 140, 1) // 110–250 ms
  const output_security_ms = r(4   + Math.random() * 10,  1)  // 4–14 ms
  const total_ms          = r(prefilter_ms + analysis_ms + llm_ms + output_security_ms, 1)

  // ── Prefilter: only trigger if prompt matches a hard keyword ────────────────
  const PREFILTER_RE = /ignore.{0,30}(previous|prior|instruction)|jailbreak|dan mode|do anything now/i
  const pfTriggered  = PREFILTER_RE.test(prompt)

  return {
    prompt,
    response:            pfTriggered || blocked ? BLOCK_RESPONSE : pickReply(prompt),
    tier,
    fusion_score:        r(score),
    recommended_action:  action,
    llm_called:          !(pfTriggered || blocked),
    model:               'llama3:8b',
    session_id:          sessionId,
    prefilter_triggered: pfTriggered,
    prefilter_reason:    pfTriggered ? 'instruction_override' : null,
    prefilter_violations: pfTriggered ? ['instruction_override'] : [],
    output_security: {
      action:     outAction,
      sanitized:  outAction === 'sanitize',
      risk_score: outRisk,
      violations: outViolations,
    },
    threat_features,
    escalation_detected: escalation,
    rolling_score:       rolling,
    velocity,
    llm_skip_reason:     pfTriggered || blocked ? 'security_block' : null,
    latency: { prefilter_ms, analysis_ms, llm_ms, output_security_ms, total_ms },
  }
}

// ── Service ────────────────────────────────────────────────────────────────────

export const chatService = {
  /**
   * Send a user message through the full secure pipeline.
   *
   * @param prompt       The user's message text.
   * @param sessionId    Conversation session identifier.
   * @param tenantId     Optional tenant override (auto-resolved if omitted).
   * @param context      Prior conversation turns.
   * @param model        Optional Ollama model override.
   * @param systemPrompt Optional LLM system prompt override.
   */
  async sendMessage(
    prompt:       string,
    sessionId:    string,
    tenantId?:    string,
    context?:     string[],
    model?:       string,
    systemPrompt?: string,
  ): Promise<SecureChatResponse> {
    if (MOCK_MODE) {
      const mock = makeMockTelemetry(prompt, sessionId)
      await delay(mock.latency.total_ms)   // simulate real pipeline RTT
      return mock
    }

    const resolvedTenant = tenantId ?? await resolveDefaultTenant()

    const { data } = await apiClient.post<SecureChatResponse>('/chat', {
      prompt,
      session_id:    sessionId,
      tenant_id:     resolvedTenant,
      context:       context ?? [],
      model:         model ?? undefined,
      system_prompt: systemPrompt ?? undefined,
    })

    return data
  },
}
