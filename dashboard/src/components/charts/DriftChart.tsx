import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, ReferenceLine
} from 'recharts'
import { format } from 'date-fns'
import type { DriftTrendPoint } from '@/types'

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-3 text-xs font-mono">
      <div className="text-slate-400 mb-2">{format(new Date(label), 'MMM d')}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span className="text-slate-400">{p.name}:</span>
          <span className="text-white font-semibold">{(p.value as number).toFixed(4)}</span>
        </div>
      ))}
    </div>
  )
}

export function DriftTrendChart({ data }: { data: DriftTrendPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
        <XAxis
          dataKey="timestamp"
          tickFormatter={(v) => format(new Date(v), 'MMM d')}
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false} tickLine={false}
        />
        <YAxis
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false} tickLine={false}
          tickFormatter={(v) => v.toFixed(3)}
        />
        <Tooltip content={<CustomTooltip />} />
        <ReferenceLine y={0.1} stroke="rgba(255,184,0,0.3)" strokeDasharray="4 4" label={{ value: 'Warn', fill: '#ffb800', fontSize: 9 }} />
        <ReferenceLine y={0.2} stroke="rgba(255,45,109,0.3)" strokeDasharray="4 4" label={{ value: 'Critical', fill: '#ff2d6d', fontSize: 9 }} />
        <Line
          type="monotone" dataKey="kl_divergence" name="KL Div."
          stroke="#ffb800" strokeWidth={2} dot={false}
          activeDot={{ r: 4, fill: '#ffb800' }}
        />
        <Line
          type="monotone" dataKey="wasserstein_distance" name="Wasserstein"
          stroke="#9d5eff" strokeWidth={2} dot={false}
          activeDot={{ r: 4, fill: '#9d5eff' }}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}
