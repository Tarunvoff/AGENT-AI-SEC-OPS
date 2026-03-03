import { apiClient, MOCK_MODE } from '../client'
import { mockDriftMetrics, mockDriftTrend, mockModelVersions } from '@/mock/data'
import type { DriftMetrics, DriftTrendPoint, ModelVersion } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export const driftService = {
  async getDriftMetrics(): Promise<DriftMetrics> {
    if (MOCK_MODE) { await delay(); return mockDriftMetrics }
    try {
      const { data } = await apiClient.get('/drift/status')
      const drifted = data?.drift_detected ?? false
      const kl = (data?.kl_divergence ?? data?.details?.kl_divergence ?? 0) as number
      return {
        status:               drifted ? (kl > 0.25 ? 'CRITICAL_DRIFT' : 'DRIFT_DETECTED') : 'STABLE',
        kl_divergence:        kl,
        wasserstein_distance: (data?.wasserstein_distance ?? data?.details?.wasserstein_distance ?? 0) as number,
        samples_compared:     (data?.sample_count ?? 0) as number,
        last_checked:         new Date().toISOString(),
        baseline_date:        (data?.details?.baseline_date ?? new Date(Date.now() - 30 * 86400000).toISOString()) as string,
        drift_features:       (data?.details?.drift_features ?? []) as string[],
      }
    } catch { return mockDriftMetrics }
  },

  async getDriftTrend(days = 30): Promise<DriftTrendPoint[]> {
    if (MOCK_MODE) { await delay(200); return mockDriftTrend.slice(-days) }
    try {
      // Use the metrics trends endpoint as a proxy for drift trend (no dedicated /drift/trend)
      const hours = days * 24
      const { data } = await apiClient.get(`/metrics/trends?hours=${hours}&bucket_hours=24`)
      const points: Record<string, unknown>[] = data?.time_series ?? data?.trends ?? (Array.isArray(data) ? data : [])
      return points.slice(-days).map(p => ({
        timestamp:            (p.timestamp ?? new Date().toISOString()) as string,
        kl_divergence:        (p.kl_divergence ?? (p.avg_score as number ?? 0) * 0.3) as number,
        wasserstein_distance: (p.wasserstein_distance ?? (p.avg_score as number ?? 0) * 0.2) as number,
      }))
    } catch { return mockDriftTrend.slice(-days) }
  },

  async getModelVersions(): Promise<ModelVersion[]> {
    if (MOCK_MODE) { await delay(); return mockModelVersions }
    try {
      const { data } = await apiClient.get('/model/versions')
      const list: Record<string, unknown>[] = data?.versions ?? (Array.isArray(data) ? data : [])
      const activeVer = data?.active_version
      return list.map(v => ({
        version:     String(v.version ?? v.version_id ?? ''),
        created_at:  (v.created_at ?? v.timestamp ?? new Date().toISOString()) as string,
        accuracy:    (v.accuracy ?? v.val_accuracy ?? 0) as number,
        f1_score:    (v.f1_score ?? v.f1 ?? 0) as number,
        active:      v.version === activeVer || (v.active ?? false) as boolean,
        description: (v.description ?? v.notes ?? '') as string,
      }))
    } catch { return mockModelVersions }
  },

  async hotSwapModel(version: string): Promise<{ success: boolean; active_version: string }> {
    if (MOCK_MODE) { await delay(1200); return { success: true, active_version: version } }
    try {
      // Backend: POST /model/activate/{version} where version is an integer
      const versionNum = parseInt(version, 10) || version
      const { data } = await apiClient.post(`/model/activate/${versionNum}`)
      return { success: data?.success ?? true, active_version: String(data?.active_version ?? version) }
    } catch { return { success: false, active_version: version } }
  },
}
