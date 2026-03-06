import { apiClient, MOCK_MODE } from '../client'
import { mockPipelineStatus } from '@/mock/data'
import type { PipelineStatus, PipelineComponent, ModelStatus } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

function normalizeStatus(data: Record<string, unknown>): PipelineStatus {
  // Backend /pipeline/status returns { models: { e5_embedding: {...}, bge_embedding: {...}, ... }, total_runs, avg_time_ms, ... }
  const raw = (data.components ?? data.models ?? data.pipeline ?? {}) as Record<string, unknown>
  const components: PipelineComponent[] = Array.isArray(raw)
    ? raw.map(normComp)
    : Object.entries(raw).map(([id, v]) => normComp({ id, ...(v as Record<string, unknown>) }))

  // Compute overall from components
  const hasOffline = components.some(c => c.status === 'OFFLINE')
  const hasDegraded = components.some(c => c.status === 'DEGRADED')
  const computedOverall: ModelStatus = hasOffline ? 'DEGRADED' : hasDegraded ? 'DEGRADED' : 'HEALTHY'

  return {
    overall_status:          (data.overall_status ?? data.status ?? computedOverall) as ModelStatus,
    components:              components.length ? components : mockPipelineStatus.components,
    faiss_index_count:       (data.faiss_index_count       ?? data.vector_count    ?? 0) as number,
    faiss_index_size_mb:     (data.faiss_index_size_mb     ?? data.index_size_mb   ?? 0) as number,
    embedding_cache_hits:    (data.embedding_cache_hits    ?? data.cache_hits      ?? 0) as number,
    embedding_cache_misses:  (data.embedding_cache_misses  ?? data.cache_misses    ?? 0) as number,
  }
}

function normComp(c: Record<string, unknown>): PipelineComponent {
  const loadedRaw = c.loaded ?? c.status
  const statusRaw = (() => {
    if (typeof c.status === 'string') return c.status.toUpperCase()
    if (loadedRaw === true) return 'HEALTHY'
    if (loadedRaw === false) return 'OFFLINE'
    return 'HEALTHY'
  })()
  const statusMap: Record<string, ModelStatus> = {
    HEALTHY: 'HEALTHY', OK: 'HEALTHY', RUNNING: 'HEALTHY', LOADED: 'HEALTHY',
    LOADING: 'LOADING', DEGRADED: 'DEGRADED', ERROR: 'DEGRADED',
    OFFLINE: 'OFFLINE', DOWN: 'OFFLINE', NOT_LOADED: 'OFFLINE',
  }
  return {
    id:             (c.id          ?? c.model_name ?? 'unknown') as string,
    name:           (c.name        ?? c.model_name ?? c.id      ?? 'Unknown') as string,
    description:    (c.description ?? '') as string,
    status:         statusMap[statusRaw] ?? 'HEALTHY',
    version:        (c.version     ?? c.model_version ?? '1.0') as string,
    avg_latency_ms: (c.avg_latency_ms ?? c.avg_time_ms ?? c.avg_ms ?? 0) as number,
    error_rate:     (c.error_rate  ?? c.error_count  ?? 0) as number,
    last_inference: (c.last_inference ?? c.last_used ?? new Date().toISOString()) as string,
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
