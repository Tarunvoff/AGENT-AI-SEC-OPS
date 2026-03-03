import { useState, useEffect } from 'react'
import { motion } from 'framer-motion'
import { Users, Settings, Shield, Activity, Ban, Sliders } from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { cn, formatNumber, formatPercent } from '@/lib/utils'
import { tenantService } from '@/api'
import { mockTenants } from '@/mock/data'
import type { TenantConfig } from '@/types'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell
} from 'recharts'

export default function TenantControl() {
  const [tenants, setTenants] = useState<TenantConfig[]>(mockTenants)
  const [selected, setSelected] = useState<TenantConfig | null>(null)
  const [saving, setSaving] = useState(false)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    tenantService.getTenants().then(setTenants).catch(() => {}).finally(() => setLoading(false))
  }, [])

  const handleSave = async () => {
    if (!selected) return
    setSaving(true)
    try {
      const updated = await tenantService.updateTenant(selected.tenant_id, selected)
      setTenants((ts) => ts.map((t) => t.tenant_id === updated.tenant_id ? updated : t))
    } catch { /* silent */ }
    finally { setSaving(false) }
  }

  const chartData = tenants.map((t) => ({
    name: t.name.split(' ')[0],
    requests: t.total_requests,
    blocked: t.block_count,
    rate: t.block_count / Math.max(t.total_requests, 1),
  }))

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <Users className="w-5 h-5 text-violet-400" />
          Multi-Tenant Control Center
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">Manage tenant policies, thresholds, and rate limits</p>
      </div>

      <div className="grid grid-cols-3 gap-4">
        {/* Tenant Grid */}
        <div className="col-span-2 space-y-4">
          {/* Tenant Cards */}
          <div className="grid grid-cols-2 gap-3">
            {tenants.map((t) => (
              <motion.button
                key={t.tenant_id}
                whileHover={{ scale: 1.01 }}
                whileTap={{ scale: 0.99 }}
                onClick={() => setSelected({ ...t })}
                className={cn(
                  'glass-card rounded-xl p-4 text-left transition-all duration-200',
                  selected?.tenant_id === t.tenant_id
                    ? 'border-violet-500/40 shadow-glow-violet'
                    : 'hover:border-[#252c3d]'
                )}
              >
                <div className="flex items-start justify-between mb-3">
                  <div>
                    <div className="font-semibold text-sm text-white">{t.name}</div>
                    <div className="text-[10px] text-slate-500 font-mono mt-0.5">{t.tenant_id}</div>
                  </div>
                  <span className={cn(
                    'text-[9px] font-mono font-bold px-2 py-0.5 rounded-full border',
                    t.active
                      ? 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30'
                      : 'text-slate-500 bg-slate-500/10 border-slate-500/30'
                  )}>
                    {t.active ? 'ACTIVE' : 'PAUSED'}
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2 text-xs">
                  <div>
                    <div className="text-slate-500 text-[10px]">Requests</div>
                    <div className="text-slate-200 font-mono font-semibold">{formatNumber(t.total_requests, true)}</div>
                  </div>
                  <div>
                    <div className="text-slate-500 text-[10px]">Block Rate</div>
                    <div className="text-rose-400 font-mono font-semibold">
                      {formatPercent(t.block_count / Math.max(t.total_requests, 1))}
                    </div>
                  </div>
                  <div>
                    <div className="text-slate-500 text-[10px]">Block Threshold</div>
                    <div className="text-amber-400 font-mono font-semibold">{t.block_threshold.toFixed(2)}</div>
                  </div>
                  <div>
                    <div className="text-slate-500 text-[10px]">Rate Limit</div>
                    <div className="text-cyan-400 font-mono font-semibold">{t.rate_limit_rpm} rpm</div>
                  </div>
                </div>
              </motion.button>
            ))}
          </div>

          {/* Comparison Chart */}
          <Card>
            <CardHeader>
              <CardTitle>Tenant Comparison</CardTitle>
              <span className="text-xs text-slate-500 font-mono">requests vs blocked</span>
            </CardHeader>
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={chartData} barSize={18} barGap={3}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                <XAxis dataKey="name" tick={{ fill: '#475569', fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: '#475569', fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip
                  contentStyle={{ background: '#0a0b0f', border: '1px solid #1a1f2e', borderRadius: 8, fontSize: 11 }}
                  labelStyle={{ color: '#cbd5e1' }}
                />
                <Bar dataKey="requests" name="Requests" radius={[4, 4, 0, 0]}>
                  {chartData.map((_, i) => <Cell key={i} fill="rgba(157,94,255,0.6)" />)}
                </Bar>
                <Bar dataKey="blocked" name="Blocked" radius={[4, 4, 0, 0]}>
                  {chartData.map((_, i) => <Cell key={i} fill="rgba(255,45,109,0.6)" />)}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </Card>
        </div>

        {/* Config Editor */}
        <div>
          {selected ? (
            <Card glow="violet" className="sticky top-20">
              <CardHeader>
                <CardTitle>Configure Tenant</CardTitle>
                <button
                  onClick={() => setSelected(null)}
                  className="text-xs text-slate-500 hover:text-slate-300 transition-colors"
                >
                  ✕ Close
                </button>
              </CardHeader>

              <div className="space-y-4">
                <div>
                  <label className="text-xs text-slate-500 block mb-1">Tenant Name</label>
                  <input
                    value={selected.name}
                    onChange={(e) => setSelected({ ...selected, name: e.target.value })}
                    className="cyber-input w-full text-sm"
                  />
                </div>

                <ThresholdSlider
                  label="Block Threshold"
                  value={selected.block_threshold}
                  onChange={(v) => setSelected({ ...selected, block_threshold: v })}
                  color="#ff2d6d"
                />

                <ThresholdSlider
                  label="Escalate Threshold"
                  value={selected.escalate_threshold}
                  onChange={(v) => setSelected({ ...selected, escalate_threshold: v })}
                  color="#ffb800"
                />

                <div>
                  <label className="text-xs text-slate-500 block mb-2">Rate Limit (req/min)</label>
                  <div className="flex items-center gap-2">
                    <input
                      type="range"
                      min={50} max={2000} step={50}
                      value={selected.rate_limit_rpm}
                      onChange={(e) => setSelected({ ...selected, rate_limit_rpm: Number(e.target.value) })}
                      className="flex-1 accent-cyan-400"
                    />
                    <span className="text-sm font-mono text-cyan-400 w-16 text-right">{selected.rate_limit_rpm}</span>
                  </div>
                </div>

                <div className="flex items-center justify-between py-2 border-t border-[#1a1f2e]">
                  <span className="text-xs text-slate-400">Status</span>
                  <button
                    onClick={() => setSelected({ ...selected, active: !selected.active })}
                    className={cn(
                      'text-xs font-mono font-bold px-3 py-1 rounded-full border transition-all',
                      selected.active
                        ? 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30'
                        : 'text-slate-500 bg-slate-500/10 border-[#1a1f2e]'
                    )}
                  >
                    {selected.active ? 'ACTIVE' : 'PAUSED'}
                  </button>
                </div>

                <Button
                  variant="secondary"
                  className="w-full"
                  loading={saving}
                  icon={<Settings className="w-4 h-4" />}
                  onClick={handleSave}
                >
                  Save Configuration
                </Button>
              </div>
            </Card>
          ) : (
            <Card className="flex flex-col items-center justify-center py-16 text-center">
              <Sliders className="w-8 h-8 text-slate-600 mb-3" />
              <p className="text-sm text-slate-500">Select a tenant to configure</p>
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}

// ─── Threshold Slider ─────────────────────────────────────────────────────────
function ThresholdSlider({ label, value, onChange, color }: { label: string; value: number; onChange: (v: number) => void; color: string }) {
  return (
    <div>
      <div className="flex justify-between mb-2">
        <label className="text-xs text-slate-500">{label}</label>
        <span className="text-xs font-mono font-semibold" style={{ color }}>{value.toFixed(2)}</span>
      </div>
      <input
        type="range"
        min={0.1} max={0.99} step={0.01}
        value={value}
        onChange={(e) => onChange(Number(e.target.value))}
        className="w-full"
        style={{ accentColor: color }}
      />
      <div className="flex justify-between text-[10px] text-slate-700 font-mono">
        <span>0.10</span>
        <span>0.55</span>
        <span>0.99</span>
      </div>
    </div>
  )
}
