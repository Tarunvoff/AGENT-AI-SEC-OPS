import { create } from 'zustand'
import { healthService } from '@/api'
import type { SystemHealth, SystemMetrics } from '@/types'

interface SystemStore {
  health: SystemHealth | null
  metrics: SystemMetrics | null
  loading: boolean
  error: string | null
  fetchAll: () => Promise<void>
}

export const useSystemStore = create<SystemStore>((set) => ({
  health: null,
  metrics: null,
  loading: false,
  error: null,

  fetchAll: async () => {
    set({ loading: true, error: null })
    try {
      const [health, metrics] = await Promise.all([
        healthService.getHealth(),
        healthService.getMetrics(),
      ])
      set({ health, metrics, loading: false })
    } catch (err) {
      set({ error: (err as Error).message, loading: false })
    }
  },
}))
