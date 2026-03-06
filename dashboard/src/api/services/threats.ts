import { apiClient, MOCK_MODE } from '../client'
import { mockThreatAnalysis } from '@/mock/data'
import type { ThreatAnalysis, ThreatTier, RecommendedAction } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

// ── Tenant ID resolution ─────────────────────────────────────────────────────
// Cache the resolved tenant so we only fetch once per session.
let _resolvedTenantId: string | null = null

async function resolveDefaultTenant(): Promise<string> {
  // 1. Explicitly set in env
  const envTenant = import.meta.env.VITE_DEFAULT_TENANT as string | undefined
  if (envTenant) return envTenant

  // 2. Already resolved this session
  if (_resolvedTenantId) return _resolvedTenantId as string

  try {
    // 3. Fetch real tenant list
    const { data } = await apiClient.get('/tenants')
    const list: Array<{ tenant_id: string }> = data?.tenants ?? (Array.isArray(data) ? data : [])
    if (list.length > 0) {
      _resolvedTenantId = list[0].tenant_id
      return list[0].tenant_id
    }

    // 4. No tenants — create 'default' once
    const { data: created } = await apiClient.post('/tenants', { tenant_id: 'default' })
    const newId: string = created?.tenant?.tenant_id ?? created?.tenant_id ?? 'default'
    _resolvedTenantId = newId
    return newId
  } catch {
    return 'default'
  }
}

// Backend AnalyzeResponse → frontend ThreatAnalysis
function normalizeAnalysis(data: Record<string, unknown>, prompt: string): ThreatAnalysis {
  const threat = (data.threat_object ?? {}) as Record<string, unknown>
  const features = (data.features ?? {}) as Record<string, number>
  return {
    request_id:          (data.session_id ?? `req_${Math.random().toString(36).slice(2, 10)}`) as string,
    timestamp:           new Date().toISOString(),
    prompt,
    fusion_score:        (data.fusion_score ?? 0) as number,
    tier:                (data.tier ?? data.threat_level ?? 'SAFE') as ThreatTier,
    recommended_action:  (data.recommended_action ?? 'ALLOW') as RecommendedAction,
    escalation_required: (data.escalation_detected ?? false) as boolean,
    velocity_flag:       ((data.velocity as number ?? 0) > 0.8),
    intent_distribution: (threat.intent_distribution ?? data.intent_distribution ?? {
      harmful_request: 0, jailbreak: 0, data_extraction: 0, manipulation: 0, benign: 1,
    }) as ThreatAnalysis['intent_distribution'],
    sentiment_scores: (threat.sentiment_scores ?? data.sentiment_scores ?? {
      negative: 0, neutral: 1, positive: 0, compound: 0,
    }) as ThreatAnalysis['sentiment_scores'],
    feature_vector: {
      semantic_risk:       features.semantic_risk       ?? 0,
      sentiment_hostility: features.sentiment_hostility ?? 0,
      intent_malice:       features.intent_malice       ?? 0,
      trajectory_threat:   features.trajectory_threat   ?? 0,
      entity_risk:         features.entity_risk         ?? 0,
      velocity_anomaly:    features.velocity_anomaly    ?? (data.velocity as number ?? 0),
    },
    entities_detected: (threat.entities_detected ?? data.entities_detected ?? []) as string[],
    similar_threats:   (threat.similar_threats   ?? data.similar_threats   ?? []) as ThreatAnalysis['similar_threats'],
    processing_ms:     (threat.processing_ms     ?? data.processing_ms     ?? 0) as number,
  }
}

export const threatService = {
  async analyzePrompt(prompt: string, tenantId?: string): Promise<ThreatAnalysis> {
    if (MOCK_MODE) {
      await delay(600 + Math.random() * 400)
      return {
        ...mockThreatAnalysis,
        prompt,
        request_id: `req_${Math.random().toString(36).slice(2, 10)}`,
        timestamp: new Date().toISOString(),
        fusion_score: 0.2 + Math.random() * 0.75,
      }
    }
    const sessionId = `ses_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
    const resolvedTenant = tenantId ?? await resolveDefaultTenant()
    const { data } = await apiClient.post('/analyze', {
      prompt,
      session_id: sessionId,
      tenant_id:  resolvedTenant,
      context:    [],
    })
    return normalizeAnalysis(data, prompt)
  },

  async getRecentThreats(limit = 50): Promise<ThreatAnalysis[]> {
    if (MOCK_MODE) {
      await delay(300)
      return Array.from({ length: limit }, (_, i) => ({
        ...mockThreatAnalysis,
        request_id: `req_${i.toString(36).padStart(8, '0')}`,
        timestamp: new Date(Date.now() - i * 30000).toISOString(),
        fusion_score: Math.random(),
      }))
    }
    try {
      const { data } = await apiClient.get(`/events/recent?limit=${limit}`)
      const events: Record<string, unknown>[] = data?.events ?? (Array.isArray(data) ? data : [])
      return events
        .filter(ev => ev && (ev.prompt || ev.session_id))
        .map(ev => normalizeAnalysis(ev, (ev.prompt ?? '') as string))
    } catch { return [] }
  },
}
