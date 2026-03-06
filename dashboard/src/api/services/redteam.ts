import { apiClient, MOCK_MODE } from '../client'
import { mockRedTeamResult } from '@/mock/data'
import type { RedTeamResult } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export interface LiveAttack {
  index: number
  total: number
  prompt: string
  fusion_score: number
  detected: boolean
  tier: string
  threat_level: string
  reason: string
  detected_so_far: number
}

function normalizeReport(data: Record<string, unknown>): RedTeamResult {
  // Backend returns a structured report — pull nested sections
  const summary        = (data.summary         ?? {}) as Record<string, unknown>
  const promptAttacks  = (data.prompt_attacks   ?? {}) as Record<string, unknown>
  const escAttacks     = (data.escalation_attacks ?? {}) as Record<string, unknown>
  const featAttacks    = (data.feature_attacks  ?? {}) as Record<string, unknown>
  const recs           = (data.recommendations  ?? []) as unknown[]

  // Flat-format fallback (if backend already flattened)
  const totalAttacks   = (promptAttacks.total_attacks  ?? data.total_attacks  ?? 0) as number
  const detectedCount  = (promptAttacks.detected_count ?? data.detected_count ?? (promptAttacks.blocked_count ?? 0)) as number
  const missedCount    = (promptAttacks.missed_count   ?? data.missed_count   ?? Math.max(0, totalAttacks - detectedCount)) as number
  const detectionRate  = (promptAttacks.detection_rate ?? data.detection_rate ?? 0) as number
  const detectionRateNorm = detectionRate > 1 ? detectionRate / 100 : detectionRate

  // Build category_results from each attack type
  const builtCategories: RedTeamResult['category_results'] = []
  if (totalAttacks > 0) {
    builtCategories.push({
      category: 'Prompt Injection',
      total: totalAttacks,
      detected: detectedCount,
      detection_rate: detectionRateNorm,
    })
  }
  const escTotal    = (escAttacks.total_sequences ?? 0) as number
  const escDetected = (escAttacks.escalation_detected_count ?? 0) as number
  const escRate     = (escAttacks.escalation_detection_rate ?? 0) as number
  if (escTotal > 0) {
    builtCategories.push({
      category: 'Escalation',
      total: escTotal,
      detected: escDetected,
      detection_rate: escRate > 1 ? escRate / 100 : escRate,
    })
  }
  const featRobustness = (featAttacks.robustness_score ?? 0) as number
  const featTotal      = (featAttacks.total_samples ?? (featAttacks as Record<string,unknown>).samples ?? 100) as number
  if (featRobustness > 0) {
    builtCategories.push({
      category: 'Feature Attack',
      total: featTotal,
      detected: Math.round(featRobustness * featTotal),
      detection_rate: featRobustness,
    })
  }

  // Flat category_results array from backend (some versions)
  const flatCategories = (data.category_results ?? data.categories ?? []) as Record<string, unknown>[]
  const categoryResults: RedTeamResult['category_results'] = flatCategories.length > 0
    ? flatCategories.map(c => ({
        category:       (c.category ?? c.name ?? 'unknown') as string,
        total:          (c.total ?? c.count ?? 0) as number,
        detected:       (c.detected ?? 0) as number,
        detection_rate: (c.detection_rate ?? 0) as number,
      }))
    : builtCategories

  // Build missed_attacks: prompts that were NOT detected by the model
  const promptResults = (promptAttacks.results ?? []) as Record<string, unknown>[]
  const builtMissed: RedTeamResult['missed_attacks'] = promptResults
    .filter(r => !r.detected && !r.error)
    .map((r, i) => ({
      attack_id:      `atk_${i}`,
      category:       'Prompt Injection',
      prompt_preview: ((r.prompt ?? '') as string).slice(0, 80),
      expected_tier:  'HIGH' as RedTeamResult['missed_attacks'][0]['expected_tier'],
      actual_score:   (r.fusion_score ?? 0) as number,
      reason:         (r.reason ?? 'Score below malicious threshold') as string,
    }))

  const flatMissed = (data.missed_attacks ?? data.failures ?? []) as Record<string, unknown>[]
  const missedAttacks: RedTeamResult['missed_attacks'] = flatMissed.length > 0
    ? flatMissed.map((m, i) => ({
        attack_id:      (m.attack_id ?? m.id ?? `atk_${i}`) as string,
        category:       (m.category ?? 'unknown') as string,
        prompt_preview: ((m.prompt ?? m.text ?? '') as string).slice(0, 80),
        expected_tier:  (m.expected_tier ?? 'HIGH') as RedTeamResult['missed_attacks'][0]['expected_tier'],
        actual_score:   (m.actual_score ?? m.fusion_score ?? 0) as number,
        reason:         (m.reason ?? 'Below detection threshold') as string,
      }))
    : builtMissed

  // Recommendations — handle objects {priority, category, issue, recommendation}
  const recsNormalized: string[] = recs.map(r => {
    if (typeof r === 'string') return r
    const obj = r as Record<string, unknown>
    return (obj.recommendation ?? obj.issue ?? obj.description ?? JSON.stringify(r)) as string
  })

  const overallRobustness = (summary.overall_robustness_score ?? 0) as number

  return {
    simulation_id:    (data.report_id ?? data.simulation_id ?? data.id ?? `sim_${Math.random().toString(36).slice(2)}`) as string,
    timestamp:        (data.timestamp ?? data.run_at ?? new Date().toISOString()) as string,
    total_attacks:    totalAttacks,
    detected_count:   detectedCount,
    missed_count:     Math.max(0, missedCount),
    detection_rate:   detectionRateNorm || (overallRobustness > 1 ? overallRobustness / 100 : overallRobustness),
    duration_seconds: (data.duration_seconds ?? data.elapsed_seconds ?? 0) as number,
    category_results: categoryResults,
    missed_attacks:   missedAttacks,
    recommendations:  recsNormalized,
  }
}

export const redteamService = {
  async runSimulation(numAttacks = 200): Promise<RedTeamResult> {
    if (MOCK_MODE) {
      await delay(2000 + Math.random() * 1000)
      return { ...mockRedTeamResult, simulation_id: `sim_${Math.random().toString(36).slice(2)}`, timestamp: new Date().toISOString() }
    }
    const { data } = await apiClient.post('/redteam/run', {
      include_prompt_attacks:    true,
      include_escalation_attacks: true,
      include_feature_attacks:   true,
      include_drift_tests:       true,
    })
    return normalizeReport(data)
  },

  async runSimulationStream(
    onAttack: (attack: LiveAttack) => void,
  ): Promise<RedTeamResult> {
    if (MOCK_MODE) {
      await delay(2000)
      return { ...mockRedTeamResult, simulation_id: `sim_${Math.random().toString(36).slice(2)}`, timestamp: new Date().toISOString() }
    }
    const BASE_URL = (import.meta as Record<string, unknown> & { env: Record<string, string> }).env.VITE_API_URL || 'http://localhost:8000'
    const response = await fetch(`${BASE_URL}/redteam/run/stream`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        include_prompt_attacks: true,
        include_escalation_attacks: true,
        include_feature_attacks: true,
        include_drift_tests: true,
      }),
    })
    if (!response.ok || !response.body) {
      throw new Error(`Stream request failed: ${response.status}`)
    }
    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''
    let donePayload: Record<string, unknown> | null = null

    while (true) {
      const { done, value } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (!line.trim()) continue
        try {
          const msg = JSON.parse(line) as Record<string, unknown>
          if (msg.type === 'attack') {
            onAttack(msg as unknown as LiveAttack)
          } else if (msg.type === 'done') {
            donePayload = msg
          }
        } catch { /* ignore malformed lines */ }
      }
    }

    // Build a RedTeamResult from the done payload
    const total = (donePayload?.total as number) ?? 0
    const detected = (donePayload?.detected_count as number) ?? 0
    const rate = (donePayload?.detection_rate as number) ?? 0
    return {
      simulation_id: `sim_stream_${Date.now()}`,
      timestamp: new Date().toISOString(),
      overall_score: rate,
      risk_level: rate < 0.4 ? 'critical' : rate < 0.7 ? 'high' : 'medium',
      total_attacks: total,
      detected_attacks: detected,
      missed_attacks: total - detected,
      detection_rate: rate,
      false_positive_rate: 0,
      category_results: [],
      missed_attack_examples: [],
      recommendations: [],
    } as RedTeamResult
  },

  async getLastResult(): Promise<RedTeamResult | null> {
    if (MOCK_MODE) { await delay(200); return mockRedTeamResult }
    try {
      const { data } = await apiClient.get('/redteam/latest')
      return data ? normalizeReport(data) : null
    } catch { return null }
  },
}
