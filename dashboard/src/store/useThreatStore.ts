import { create } from 'zustand'
import { threatService } from '@/api'
import type { ThreatAnalysis } from '@/types'

interface ThreatStore {
  analysisResult: ThreatAnalysis | null
  recentThreats: ThreatAnalysis[]
  analyzing: boolean
  error: string | null
  analyzePrompt: (prompt: string, tenantId?: string) => Promise<void>
  fetchRecent: () => Promise<void>
  clearResult: () => void
}

export const useThreatStore = create<ThreatStore>((set) => ({
  analysisResult: null,
  recentThreats: [],
  analyzing: false,
  error: null,

  analyzePrompt: async (prompt, tenantId) => {
    set({ analyzing: true, error: null })
    try {
      const result = await threatService.analyzePrompt(prompt, tenantId)
      set((state) => ({
        analysisResult: result,
        recentThreats: [result, ...state.recentThreats].slice(0, 100),
        analyzing: false,
      }))
    } catch (err) {
      set({ error: (err as Error).message, analyzing: false })
    }
  },

  fetchRecent: async () => {
    try {
      const threats = await threatService.getRecentThreats(50)
      set({ recentThreats: threats })
    } catch { /* silent */ }
  },

  clearResult: () => set({ analysisResult: null }),
}))
