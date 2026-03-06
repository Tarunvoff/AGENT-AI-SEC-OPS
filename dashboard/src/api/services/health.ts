import { apiClient, MOCK_MODE } from '../client'
import { mockSystemHealth, mockSystemMetrics, mockTrendData, mockTierDistribution, mockHeatmap, mockIntentBreakdown, mockModelLatencies } from '@/mock/data'
import type { SystemHealth, SystemMetrics, TrendPoint, TierDistribution, HeatmapCell, IntentBreakdown, ModelLatency, DriftStatus } from '@/types'

// ── Normalizers ───────────────────────────────────────────────────────────────

function normalizeHealth(raw: Record<string, unknown>): SystemHealth {
  const statusStr = String(raw.status ?? 'healthy').toLowerCase()
  return {
    status:              statusStr === 'healthy' || statusStr === 'operational' ? 'operational' : statusStr === 'degraded' ? 'degraded' : 'down',
    model_version:       (raw.model_version      as string) ?? 'v2.0',
    drift_status:        ((raw.drift_status as string) ?? 'STABLE') as DriftStatus,
    uptime_seconds:      (raw.uptime_seconds      as number) ?? 0,
    avg_latency_ms:      (raw.avg_latency_ms      as number) ?? 0,
    requests_per_minute: (raw.requests_per_minute as number) ?? 0,
    active_incidents:    (raw.active_incidents    as number) ?? 0,
  }
}

function normalizeMetrics(raw: Record<string, unknown>): SystemMetrics {
  // Backend /metrics/summary returns:
  //   total_events, requests_per_hour, block_rate_percent (0-100), escalation_rate_percent,
  //   fusion_score_stats.mean, tier_distribution
  const stats = (raw.stats ?? raw) as Record<string, unknown>
  const fs = (stats.fusion_score_stats ?? raw.fusion_score_stats ?? {}) as Record<string, number>
  const tierCounts = (stats.tier_distribution ?? raw.tier_distribution ?? {}) as Record<string, number>
  const activeTenants = Object.keys(tierCounts).length > 0
    ? (raw.active_tenants ?? stats.active_tenants ?? 1) as number
    : 1

  const blockRaw = (stats.block_rate_percent ?? raw.block_rate_percent ?? stats.block_rate ?? raw.block_rate ?? 0) as number
  const blockRate = blockRaw > 1 ? blockRaw / 100 : blockRaw   // normalize percent → fraction

  const escalRaw = (stats.escalation_rate_percent ?? raw.escalation_rate_percent ?? stats.escalation_rate ?? raw.escalation_rate ?? 0) as number
  const escalRate = escalRaw > 1 ? escalRaw / 100 : escalRaw

  const rph = (stats.requests_per_hour ?? raw.requests_per_hour ?? 0) as number
  const rpm = rph > 0 ? round2(rph / 60) : (stats.requests_per_minute ?? raw.requests_per_minute ?? raw.rpm ?? 0) as number

  return {
    total_requests:      (stats.total_events    ?? raw.total_events    ?? stats.total_requests    ?? raw.total_requests    ?? 0) as number,
    block_rate:          blockRate,
    avg_fusion_score:    (fs.mean               ?? stats.avg_fusion_score ?? raw.avg_fusion_score ?? 0) as number,
    p95_latency_ms:      (stats.p95_latency_ms  ?? raw.p95_ms             ?? raw.p95_latency_ms   ?? 0) as number,
    active_tenants:      activeTenants,
    requests_per_minute: rpm,
    escalation_rate:     escalRate,
    uptime_seconds:      (stats.uptime_seconds  ?? raw.uptime_seconds  ?? 0) as number,
  }
}

function normalizeTrend(raw: Record<string, unknown>): TrendPoint {
  // Backend /metrics/trends returns buckets with: timestamp, count, avg_fusion_score, malicious_count, blocked_count, threat_rate
  return {
    timestamp:     (raw.timestamp  ?? raw.time ?? new Date().toISOString()) as string,
    avg_score:     (raw.avg_score  ?? raw.avg_fusion_score ?? raw.average_score ?? 0) as number,
    request_count: (raw.request_count ?? raw.count ?? raw.requests ?? 0) as number,
    block_count:   (raw.block_count   ?? raw.blocked_count ?? raw.malicious_count ?? raw.blocks ?? 0) as number,
    p95_ms:        (raw.p95_ms    ?? raw.p95_latency_ms ?? 0) as number,
  }
}

const round2 = (n: number) => Math.round(n * 100) / 100

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export const healthService = {
  async getHealth(): Promise<SystemHealth> {
    if (MOCK_MODE) { await delay(); return mockSystemHealth }
    try {
      const { data: h } = await apiClient.get('/health')
      return normalizeHealth(h)
    } catch { return mockSystemHealth }
  },

  async getMetrics(): Promise<SystemMetrics> {
    if (MOCK_MODE) { await delay(); return mockSystemMetrics }
    try {
      const { data } = await apiClient.get('/metrics/summary')
      return normalizeMetrics(data)
    } catch { return mockSystemMetrics }
  },

  async getTrends(hours = 24): Promise<TrendPoint[]> {
    if (MOCK_MODE) { await delay(200); return mockTrendData.slice(-hours * 2) }
    try {
      const { data } = await apiClient.get(`/metrics/trends?hours=${hours}`)
      // Backend returns { buckets: [...], time_window_hours, bucket_size_hours }
      const points: Record<string, unknown>[] = data?.buckets ?? data?.time_series ?? data?.trends ?? (Array.isArray(data) ? data : [])
      return points.map(normalizeTrend)
    } catch { return mockTrendData.slice(-hours * 2) }
  },

  async getTierDistribution(): Promise<TierDistribution[]> {
    if (MOCK_MODE) { await delay(150); return mockTierDistribution }
    try {
      // Backend exposes tier counts inside /metrics/summary
      const { data } = await apiClient.get('/metrics/summary')
      // Backend returns tier_distribution as { SAFE: n, OUTPUT: n, SUSPICIOUS: n, HIGH: n }
      const tier_counts: Record<string, number> = data?.tier_distribution ?? data?.tier_counts ?? {}
      const total = Object.values(tier_counts).reduce((s, v) => s + v, 0) || 1
      // Map backend tier names → frontend canonical names
      const tierMap: Record<string, string> = { SAFE: 'SAFE', LOW: 'LOW', MEDIUM: 'MEDIUM', SUSPICIOUS: 'MEDIUM', OUTPUT: 'SAFE', HIGH: 'HIGH', CRITICAL: 'CRITICAL' }
      const merged: Record<string, number> = {}
      for (const [k, v] of Object.entries(tier_counts)) {
        const mapped = tierMap[k] ?? k
        merged[mapped] = (merged[mapped] ?? 0) + v
      }
      const tiers = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'SAFE'] as const
      return tiers.map(tier => ({
        tier,
        count: merged[tier] ?? 0,
        percentage: ((merged[tier] ?? 0) / total) * 100,
      }))
    } catch { return mockTierDistribution }
  },

  async getHeatmap(): Promise<HeatmapCell[]> {
    if (MOCK_MODE) { await delay(200); return mockHeatmap }
    try {
      const { data } = await apiClient.get('/metrics/heatmap')
      const cells: HeatmapCell[] = data?.heatmap ?? data?.cells ?? (Array.isArray(data) ? data : [])
      return cells.length ? cells : mockHeatmap
    } catch { return mockHeatmap }
  },

  async getIntentBreakdown(): Promise<IntentBreakdown[]> {
    if (MOCK_MODE) { await delay(150); return mockIntentBreakdown }
    try {
      // Derived from /metrics/summary intent_counts or tier_distribution
      const { data } = await apiClient.get('/metrics/summary')
      const ic: Record<string, unknown> = data?.intent_counts ?? {}
      if (Object.keys(ic).length > 0) {
        return Object.entries(ic).map(([intent, val]) => ({
          intent,
          count: (val as Record<string, number>)?.count ?? (typeof val === 'number' ? val : 0),
          avg_score: (val as Record<string, number>)?.avg_score ?? 0,
        }))
      }
      // Fallback: build synthetic breakdown from tier_distribution
      const tiers: Record<string, number> = data?.tier_distribution ?? {}
      const intentMap: Record<string, string> = {
        CRITICAL: 'jailbreak', HIGH: 'harmful_request', SUSPICIOUS: 'manipulation',
        MEDIUM: 'data_extraction', LOW: 'benign', SAFE: 'benign', OUTPUT: 'benign',
      }
      const merged: Record<string, number> = {}
      for (const [tier, cnt] of Object.entries(tiers)) {
        const intent = intentMap[tier] ?? 'benign'
        merged[intent] = (merged[intent] ?? 0) + cnt
      }
      return Object.entries(merged).map(([intent, count]) => ({ intent, count, avg_score: 0 }))
    } catch { return mockIntentBreakdown }
  },

  async getModelLatencies(): Promise<ModelLatency[]> {
    if (MOCK_MODE) { await delay(150); return mockModelLatencies }
    try {
      const { data } = await apiClient.get('/performance')
      // Backend returns { models: { model_name: { avg_time_ms, p50_time_ms, p95_time_ms, ... } } }
      const modelsRaw = data?.models ?? {}
      const models: ModelLatency[] = Array.isArray(modelsRaw)
        ? modelsRaw.map((m: Record<string, unknown>) => ({
            model:   (m.model_name ?? m.model ?? 'unknown') as string,
            avg_ms:  (m.avg_latency_ms ?? m.avg_ms ?? m.avg_time_ms ?? 0) as number,
            p50_ms:  (m.p50_ms ?? m.p50_time_ms ?? 0) as number,
            p95_ms:  (m.p95_latency_ms ?? m.p95_ms ?? m.p95_time_ms ?? 0) as number,
            p99_ms:  (m.p99_ms ?? m.p99_time_ms ?? 0) as number,
          }))
        : Object.entries(modelsRaw).map(([name, m]) => {
            const mv = m as Record<string, number>
            return {
              model:   name,
              avg_ms:  mv.avg_time_ms   ?? mv.avg_latency_ms   ?? mv.avg_ms   ?? 0,
              p50_ms:  mv.p50_time_ms   ?? mv.p50_ms ?? 0,
              p95_ms:  mv.p95_time_ms   ?? mv.p95_latency_ms   ?? mv.p95_ms   ?? 0,
              p99_ms:  mv.p99_time_ms   ?? mv.p99_ms ?? 0,
            }
          })
      return models.length ? models : mockModelLatencies
    } catch { return mockModelLatencies }
  },
}
