import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell
} from 'recharts'
import type { ModelLatency, IntentBreakdown } from '@/types'

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-3 text-xs font-mono">
      <div className="font-semibold text-slate-200 mb-2">{label}</div>
      {payload.map((p: any) => (
        <div key={p.name} className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full" style={{ background: p.fill }} />
          <span className="text-slate-400">{p.name}:</span>
          <span className="text-white font-semibold">{p.value}ms</span>
        </div>
      ))}
    </div>
  )
}

export function LatencyBarChart({ data }: { data: ModelLatency[] }) {
  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }} barSize={16} barGap={4}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
        <XAxis
          dataKey="model"
          tick={{ fill: '#475569', fontSize: 9, fontFamily: 'JetBrains Mono' }}
          axisLine={false} tickLine={false}
        />
        <YAxis
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false} tickLine={false}
          tickFormatter={(v) => `${v}ms`}
        />
        <Tooltip content={<CustomTooltip />} />
        <Bar dataKey="avg_ms" name="Avg" radius={[4, 4, 0, 0]}>
          {data.map((_, i) => (
            <Cell key={i} fill="rgba(0,212,255,0.6)" />
          ))}
        </Bar>
        <Bar dataKey="p95_ms" name="P95" radius={[4, 4, 0, 0]}>
          {data.map((_, i) => (
            <Cell key={i} fill="rgba(157,94,255,0.6)" />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}

// ─── Intent Bar Chart ─────────────────────────────────────────────────────────
const INTENT_COLORS = ['#ff2d6d', '#ff7800', '#ffb800', '#9d5eff', '#00d4ff', '#00ff8c']

const IntentTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-3 text-xs font-mono">
      <div className="font-semibold text-slate-200 mb-1">{label}</div>
      <div className="text-slate-400">Count: <span className="text-white">{payload[0]?.value?.toLocaleString()}</span></div>
    </div>
  )
}

export function IntentBarChart({ data }: { data: IntentBreakdown[] }) {
  return (
    <ResponsiveContainer width="100%" height={200}>
      <BarChart data={data} layout="vertical" margin={{ top: 0, right: 16, bottom: 0, left: 0 }} barSize={14}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" horizontal={false} />
        <XAxis type="number" tick={{ fill: '#475569', fontSize: 10 }} axisLine={false} tickLine={false} />
        <YAxis
          dataKey="intent" type="category"
          tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'JetBrains Mono' }}
          width={100} axisLine={false} tickLine={false}
        />
        <Tooltip content={<IntentTooltip />} />
        <Bar dataKey="count" name="Count" radius={[0, 4, 4, 0]}>
          {data.map((_, i) => (
            <Cell key={i} fill={INTENT_COLORS[i % INTENT_COLORS.length]} fillOpacity={0.75} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  )
}
