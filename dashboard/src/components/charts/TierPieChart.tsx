import {
  PieChart, Pie, Cell, Tooltip, ResponsiveContainer, Legend
} from 'recharts'
import { tierColor } from '@/lib/utils'
import type { TierDistribution } from '@/types'

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null
  const d = payload[0].payload
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-3 text-xs font-mono">
      <div className="font-bold" style={{ color: tierColor(d.tier) }}>{d.tier}</div>
      <div className="text-slate-400">{d.count.toLocaleString()} requests</div>
      <div className="text-slate-400">{d.percentage.toFixed(1)}%</div>
    </div>
  )
}

export function TierPieChart({ data }: { data: TierDistribution[] }) {
  return (
    <ResponsiveContainer width="100%" height={220}>
      <PieChart>
        <Pie
          data={data}
          cx="50%"
          cy="50%"
          innerRadius={55}
          outerRadius={85}
          paddingAngle={3}
          dataKey="count"
        >
          {data.map((entry) => (
            <Cell
              key={entry.tier}
              fill={tierColor(entry.tier)}
              fillOpacity={0.85}
              stroke={tierColor(entry.tier)}
              strokeOpacity={0.5}
              strokeWidth={1}
            />
          ))}
        </Pie>
        <Tooltip content={<CustomTooltip />} />
        <Legend
          formatter={(value, entry: any) => (
            <span className="text-xs font-mono" style={{ color: tierColor(entry.payload.tier) }}>
              {value}
            </span>
          )}
          iconType="circle"
          iconSize={6}
        />
      </PieChart>
    </ResponsiveContainer>
  )
}
