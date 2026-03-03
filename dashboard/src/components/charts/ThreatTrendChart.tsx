import {
  LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Area, AreaChart, ReferenceLine
} from 'recharts'
import { format } from 'date-fns'
import type { TrendPoint } from '@/types'

const CustomTooltip = ({ active, payload, label }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-3 text-xs font-mono">
      <div className="text-slate-400 mb-2">{format(new Date(label), 'HH:mm MMM d')}</div>
      {payload.map((p: any) => (
        <div key={p.dataKey} className="flex items-center gap-2">
          <span className="w-2 h-2 rounded-full" style={{ background: p.color }} />
          <span className="text-slate-400">{p.name}:</span>
          <span className="text-white font-semibold">{typeof p.value === 'number' ? p.value.toFixed(3) : p.value}</span>
        </div>
      ))}
    </div>
  )
}

export function ThreatTrendChart({ data }: { data: TrendPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <AreaChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
        <defs>
          <linearGradient id="scoreGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor="#00d4ff" stopOpacity={0.3} />
            <stop offset="95%" stopColor="#00d4ff" stopOpacity={0.0} />
          </linearGradient>
          <linearGradient id="blockGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor="#ff2d6d" stopOpacity={0.25} />
            <stop offset="95%" stopColor="#ff2d6d" stopOpacity={0.0} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
        <XAxis
          dataKey="timestamp"
          tickFormatter={(v) => format(new Date(v), 'HH:mm')}
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false}
          tickLine={false}
        />
        <YAxis
          domain={[0, 1]}
          tickFormatter={(v) => v.toFixed(1)}
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false}
          tickLine={false}
        />
        <Tooltip content={<CustomTooltip />} />
        <ReferenceLine y={0.65} stroke="rgba(255,184,0,0.2)" strokeDasharray="3 3" />
        <ReferenceLine y={0.85} stroke="rgba(255,45,109,0.2)" strokeDasharray="3 3" />
        <Area
          type="monotone"
          dataKey="avg_score"
          name="Avg Score"
          stroke="#00d4ff"
          strokeWidth={2}
          fill="url(#scoreGrad)"
          dot={false}
          activeDot={{ r: 4, fill: '#00d4ff' }}
        />
      </AreaChart>
    </ResponsiveContainer>
  )
}

export function MultiTrendChart({ data }: { data: TrendPoint[] }) {
  return (
    <ResponsiveContainer width="100%" height={200}>
      <LineChart data={data} margin={{ top: 8, right: 8, bottom: 0, left: -16 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
        <XAxis
          dataKey="timestamp"
          tickFormatter={(v) => format(new Date(v), 'HH:mm')}
          tick={{ fill: '#475569', fontSize: 10 }}
          axisLine={false} tickLine={false}
        />
        <YAxis tick={{ fill: '#475569', fontSize: 10 }} axisLine={false} tickLine={false} />
        <Tooltip content={<CustomTooltip />} />
        <Line
          type="monotone" dataKey="request_count" name="Requests"
          stroke="#9d5eff" strokeWidth={1.5} dot={false}
        />
        <Line
          type="monotone" dataKey="block_count" name="Blocked"
          stroke="#ff2d6d" strokeWidth={1.5} dot={false}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}
