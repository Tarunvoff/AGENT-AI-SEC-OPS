import { apiClient, MOCK_MODE } from '../client'
import { mockAdaptiveMetrics } from '@/mock/data'
import type { AdaptiveMetrics } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export const adaptiveService = {
  async getMetrics(): Promise<AdaptiveMetrics> {
    if (MOCK_MODE) { await delay(); return mockAdaptiveMetrics }
    try {
      // Use /feedback/stats as the metrics source
      const { data } = await apiClient.get('/feedback/stats')
      const total = (data?.total_feedback ?? 0) as number
      const fp    = (data?.fp_count       ?? data?.false_positives ?? 0) as number
      const fn    = (data?.fn_count       ?? data?.false_negatives ?? 0) as number
      const malicious = (data?.malicious_count ?? total / 2) as number
      const benign    = (data?.benign_count    ?? total / 2) as number
      return {
        false_positive_rate:  malicious > 0 ? fp / malicious : 0,
        false_negative_rate:  benign > 0    ? fn / benign    : 0,
        feedback_count:       total,
        retrain_progress:     0,
        retrain_status:       'idle',
        accuracy_delta:       (data?.accuracy_delta  ?? 0) as number,
        f1_delta:             (data?.f1_delta        ?? 0) as number,
        last_retrain:         (data?.last_retrain    ?? new Date().toISOString()) as string,
        next_retrain:         (data?.next_retrain    ?? new Date(Date.now() + 86400000).toISOString()) as string,
        samples_since_retrain:(data?.samples_since_retrain ?? total) as number,
      }
    } catch { return mockAdaptiveMetrics }
  },

  async submitFeedback(
    params: {
      tenantId: string; sessionId: string; prompt: string;
      predictedLabel: string; trueLabel: string;
      fusionScore: number; featureVector: number[]
    }
  ): Promise<void> {
    if (MOCK_MODE) { await delay(300); return }
    await apiClient.post('/feedback', {
      tenant_id:       params.tenantId,
      session_id:      params.sessionId,
      prompt:          params.prompt,
      predicted_label: params.predictedLabel,
      true_label:      params.trueLabel,
      fusion_score:    params.fusionScore,
      feature_vector:  params.featureVector,
    })
  },

  async triggerRetrain(epochs = 50): Promise<{ job_id: string; estimated_minutes: number }> {
    if (MOCK_MODE) { await delay(500); return { job_id: `job_${Date.now()}`, estimated_minutes: 8 } }
    try {
      const { data } = await apiClient.post('/retrain', { epochs, activate: false })
      return {
        job_id:            (data?.job_id ?? `job_${Date.now()}`) as string,
        estimated_minutes: (data?.estimated_minutes ?? 8) as number,
      }
    } catch (e: unknown) {
      // Insufficient data returns structured 200 — still pass it through
      const resp = (e as { response?: { data: Record<string, unknown> } })?.response?.data
      if (resp?.status === 'queued') {
        return { job_id: String(resp?.reason ?? 'queued'), estimated_minutes: 10 }
      }
      throw e
    }
  },

  async getRetrainProgress(_jobId: string): Promise<{ progress: number; status: string }> {
    if (MOCK_MODE) { await delay(200); return { progress: Math.random(), status: 'training' } }
    // Poll feedback stats to derive progress proxy
    try {
      const { data } = await apiClient.get('/feedback/stats')
      return { progress: (data?.retrain_progress ?? 0.5) as number, status: 'training' }
    } catch { return { progress: 0.5, status: 'training' } }
  },
}
