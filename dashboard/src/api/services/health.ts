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
  const stats = (raw.stats ?? raw) as Record<string, unknown>
  return {
    total_requests:    (stats.total_requests    ?? raw.total_requests    ?? 0) as number,
    block_rate:        (stats.block_rate         ?? raw.block_rate         ?? 0) as number,
    avg_fusion_score:  (stats.avg_fusion_score   ?? raw.avg_fusion_score   ?? 0) as number,
    p95_latency_ms:    (stats.p95_latency_ms     ?? raw.p95_ms             ?? 0) as number,
    active_tenants:    (stats.active_tenants     ?? raw.active_tenants     ?? 0) as number,
    requests_per_minute: (stats.requests_per_minute ?? raw.rpm             ?? 0) as number,
    escalation_rate:   (stats.escalation_rate    ?? raw.escalation_rate    ?? 0) as number,
    uptime_seconds:    (stats.uptime_seconds     ?? raw.uptime_seconds     ?? 0) as number,
  }
}

function normalizeTrend(raw: Record<string, unknown>): TrendPoint {
  return {
    timestamp:     (raw.timestamp  ?? raw.time ?? new Date().toISOString()) as string,
    avg_score:     (raw.avg_score  ?? raw.average_score ?? 0) as number,
    request_count: (raw.request_count ?? raw.requests ?? 0) as number,
    block_count:   (raw.block_count   ?? raw.blocks    ?? 0) as number,
    p95_ms:        (raw.p95_ms    ?? raw.p95_latency_ms ?? 0) as number,
  }
}

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export const healthService = {
  async getHealth(): Promise<SystemHealth> {
    if (MOCK_MODE) { await delay(); return mockSystemHealth }
    try {
      // Fetch health + model version in parallel
      const [{ data: h }, { data: mv }] = await Promise.allSettled([
        apiClient.get('/health'),
        apiClient.get('/model/version'),
      ]).then(results => results.map(r => r.status === 'fulfilled' ? r.value : { data: {} }))
      return normalizeHealth({ ...h, model_version: mv?.version ?? mv?.active_version ?? 'v2.0' })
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
      const points: Record<string, unknown>[] = data?.time_series ?? data?.trends ?? (Array.isArray(data) ? data : [])
      return points.map(normalizeTrend)
    } catch { return mockTrendData.slice(-hours * 2) }
  },

  async getTierDistribution(): Promise<TierDistribution[]> {
    if (MOCK_MODE) { await delay(150); return mockTierDistribution }
    try {
      // Backend exposes tier counts inside /metrics/summary
      const { data } = await apiClient.get('/metrics/summary')
      const tier_counts: Record<string, number> = data?.tier_counts ?? data?.tier_distribution ?? {}
      const total = Object.values(tier_counts).reduce((s, v) => s + v, 0) || 1
      const tiers = ['CRITICAL', 'HIGH', 'MEDIUM', 'LOW', 'SAFE'] as const
      return tiers.map(tier => ({
        tier,
        count: tier_counts[tier] ?? 0,
        percentage: ((tier_counts[tier] ?? 0) / total) * 100,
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
      // Derived from /metrics/summary intent_counts
      const { data } = await apiClient.get('/metrics/summary')
      const ic: Record<string, unknown> = data?.intent_counts ?? {}
      return Object.entries(ic).map(([intent, val]) => ({
        intent,
        count: (val as Record<string, number>)?.count ?? (typeof val === 'number' ? val : 0),
        avg_score: (val as Record<string, number>)?.avg_score ?? 0,
      }))
    } catch { return mockIntentBreakdown }
  },

  async getModelLatencies(): Promise<ModelLatency[]> {
    if (MOCK_MODE) { await delay(150); return mockModelLatencies }
    try {
      const { data } = await apiClient.get('/performance')
      const models: Record<string, unknown>[] = data?.models ?? (Array.isArray(data) ? data : [])
      return models.map(m => ({
        model:   (m.model_name ?? m.model ?? 'unknown') as string,
        avg_ms:  (m.avg_latency_ms ?? m.avg_ms ?? 0) as number,
        p50_ms:  (m.p50_ms ?? 0) as number,
        p95_ms:  (m.p95_latency_ms ?? m.p95_ms ?? 0) as number,
        p99_ms:  (m.p99_ms ?? 0) as number,
      }))
    } catch { return mockModelLatencies }
  },
}
