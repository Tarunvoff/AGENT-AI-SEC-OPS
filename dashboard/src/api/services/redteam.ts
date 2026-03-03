import { apiClient, MOCK_MODE } from '../client'
import { mockRedTeamResult } from '@/mock/data'
import type { RedTeamResult } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

function normalizeReport(data: Record<string, unknown>): RedTeamResult {
  const stats = (data.detection_stats ?? data.stats ?? data) as Record<string, unknown>
  const categories = (data.category_results ?? data.categories ?? []) as Record<string, unknown>[]
  const missed      = (data.missed_attacks   ?? data.failures   ?? []) as Record<string, unknown>[]
  const recs        = (data.recommendations  ?? []) as unknown[]

  // Recommendations may be strings or objects { priority, category, issue, recommendation }
  const recsNormalized: string[] = recs.map(r => {
    if (typeof r === 'string') return r
    const obj = r as Record<string, unknown>
    return (obj.recommendation ?? obj.issue ?? obj.description ?? JSON.stringify(r)) as string
  })

  return {
    simulation_id:    (data.simulation_id ?? data.id ?? `sim_${Math.random().toString(36).slice(2)}`) as string,
    timestamp:        (data.timestamp ?? data.run_at ?? new Date().toISOString()) as string,
    total_attacks:    (data.total_attacks ?? stats.total ?? 0) as number,
    detected_count:   (data.detected_count ?? stats.detected ?? 0) as number,
    missed_count:     (data.missed_count   ?? stats.missed   ?? 0) as number,
    detection_rate:   (data.detection_rate ?? stats.detection_rate ?? 0) as number,
    duration_seconds: (data.duration_seconds ?? data.elapsed_seconds ?? 0) as number,
    category_results: categories.map(c => ({
      category:       (c.category ?? c.name ?? 'unknown') as string,
      total:          (c.total ?? c.count ?? 0) as number,
      detected:       (c.detected ?? 0) as number,
      detection_rate: (c.detection_rate ?? (c.detected as number ?? 0) / Math.max(c.total as number ?? 1, 1)) as number,
    })),
    missed_attacks: missed.map((m, i) => ({
      attack_id:      (m.attack_id ?? m.id ?? `atk_${i}`) as string,
      category:       (m.category ?? 'unknown') as string,
      prompt_preview: ((m.prompt ?? m.text ?? '') as string).slice(0, 80),
      expected_tier:  (m.expected_tier ?? 'HIGH') as RedTeamResult['missed_attacks'][0]['expected_tier'],
      actual_score:   (m.actual_score ?? m.fusion_score ?? 0) as number,
      reason:         (m.reason ?? 'Below detection threshold') as string,
    })),
    recommendations: recsNormalized,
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

  async getLastResult(): Promise<RedTeamResult | null> {
    if (MOCK_MODE) { await delay(200); return mockRedTeamResult }
    try {
      const { data } = await apiClient.get('/redteam/latest')
      return data ? normalizeReport(data) : null
    } catch { return null }
  },
}
