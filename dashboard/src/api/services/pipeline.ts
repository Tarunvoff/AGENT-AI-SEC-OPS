import { apiClient, MOCK_MODE } from '../client'
import { mockPipelineStatus } from '@/mock/data'
import type { PipelineStatus, PipelineComponent, ModelStatus } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

function normalizeStatus(data: Record<string, unknown>): PipelineStatus {
  // Backend may return nested component maps or arrays
  const raw = (data.components ?? data.models ?? data.pipeline ?? {}) as Record<string, unknown>
  const components: PipelineComponent[] = Array.isArray(raw)
    ? raw.map(normComp)
    : Object.entries(raw).map(([id, v]) => normComp({ id, ...(v as Record<string, unknown>) }))

  return {
    overall_status:          (data.overall_status ?? data.status ?? 'HEALTHY') as ModelStatus,
    components:              components.length ? components : mockPipelineStatus.components,
    faiss_index_count:       (data.faiss_index_count       ?? data.vector_count         ?? 0) as number,
    faiss_index_size_mb:     (data.faiss_index_size_mb     ?? data.index_size_mb        ?? 0) as number,
    embedding_cache_hits:    (data.embedding_cache_hits    ?? data.cache_hits           ?? 0) as number,
    embedding_cache_misses:  (data.embedding_cache_misses  ?? data.cache_misses         ?? 0) as number,
  }
}

function normComp(c: Record<string, unknown>): PipelineComponent {
  const statusRaw = String(c.status ?? 'HEALTHY').toUpperCase()
  const statusMap: Record<string, ModelStatus> = { HEALTHY: 'HEALTHY', OK: 'HEALTHY', RUNNING: 'HEALTHY', LOADING: 'LOADING', DEGRADED: 'DEGRADED', ERROR: 'DEGRADED', OFFLINE: 'OFFLINE', DOWN: 'OFFLINE' }
  return {
    id:               (c.id          ?? c.model_name ?? 'unknown') as string,
    name:             (c.name        ?? c.model_name ?? c.id      ?? 'Unknown') as string,
    description:      (c.description ?? '') as string,
    status:           statusMap[statusRaw] ?? 'HEALTHY',
    version:          (c.version     ?? c.model_version ?? '1.0') as string,
    avg_latency_ms:   (c.avg_latency_ms   ?? c.avg_ms        ?? 0) as number,
    error_rate:       (c.error_rate       ?? c.error_ratio   ?? 0) as number,
    last_inference:   (c.last_inference   ?? c.last_used     ?? new Date().toISOString()) as string,
  }
}

export const pipelineService = {
  async getStatus(): Promise<PipelineStatus> {
    if (MOCK_MODE) { await delay(); return mockPipelineStatus }
    try {
      const { data } = await apiClient.get('/pipeline/status')
      return normalizeStatus(data)
    } catch { return mockPipelineStatus }
  },

  async reloadComponent(componentId: string): Promise<{ success: boolean }> {
    if (MOCK_MODE) { await delay(800); return { success: true } }
    // Backend: POST /pipeline/reload with body { model_name: "..." }
    const { data } = await apiClient.post('/pipeline/reload', { model_name: componentId })
    return { success: data?.success ?? true }
  },
}
