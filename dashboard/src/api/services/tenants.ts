import { apiClient, MOCK_MODE } from '../client'
import { mockTenants } from '@/mock/data'
import type { TenantConfig } from '@/types'

const delay = (ms = 300) => new Promise((r) => setTimeout(r, ms))

export const tenantService = {
  async getTenants(): Promise<TenantConfig[]> {
    if (MOCK_MODE) { await delay(); return mockTenants }
    try {
      const { data } = await apiClient.get('/tenants')
      // Backend returns { tenants: [...], count: N }
      const list: Record<string, unknown>[] = data?.tenants ?? (Array.isArray(data) ? data : [])
      return list.map(t => ({
        tenant_id:          (t.tenant_id ?? '') as string,
        name:               (t.name ?? t.tenant_id ?? '') as string,
        block_threshold:    (t.custom_threshold ?? t.block_threshold ?? 0.7) as number,
        escalate_threshold: (t.escalate_threshold ?? 0.5) as number,
        tier_mapping:       (t.custom_tier_mapping ?? t.tier_mapping ?? {}) as TenantConfig['tier_mapping'],
        rate_limit_rpm:     ((t.rate_limit_policy as Record<string,number>)?.rpm ?? t.rate_limit_rpm ?? 300) as number,
        active:             (t.active ?? true) as boolean,
        total_requests:     (t.total_requests ?? 0) as number,
        block_count:        (t.block_count ?? 0) as number,
        created_at:         (t.created_at ?? new Date().toISOString()) as string,
      }) as TenantConfig)
    } catch { return mockTenants }
  },

  async updateTenant(tenantId: string, updates: Partial<TenantConfig>): Promise<TenantConfig> {
    if (MOCK_MODE) {
      await delay(400)
      return { ...mockTenants[0], ...updates, tenant_id: tenantId }
    }
    const { data } = await apiClient.patch(`/tenants/${tenantId}`, updates)
    return data
  },

  async createTenant(config: Omit<TenantConfig, 'tenant_id' | 'total_requests' | 'block_count' | 'created_at'>): Promise<TenantConfig> {
    if (MOCK_MODE) {
      await delay(500)
      return {
        ...config, tenant_id: `tenant_${Date.now()}`,
        total_requests: 0, block_count: 0, created_at: new Date().toISOString(),
      }
    }
    const { data } = await apiClient.post('/tenants', config)
    return data
  },
}
