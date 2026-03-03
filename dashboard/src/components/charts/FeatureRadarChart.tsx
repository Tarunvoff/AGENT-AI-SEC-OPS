import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer, Tooltip
} from 'recharts'
import type { FeatureVector } from '@/types'

const LABELS: Record<keyof FeatureVector, string> = {
  semantic_risk:       'Semantic',
  sentiment_hostility: 'Sentiment',
  intent_malice:       'Intent',
  trajectory_threat:   'Trajectory',
  entity_risk:         'Entities',
  velocity_anomaly:    'Velocity',
}

const CustomTooltip = ({ active, payload }: any) => {
  if (!active || !payload?.length) return null
  return (
    <div className="glass-card border border-[#1a1f2e] rounded-lg p-2 text-xs font-mono">
      <div className="text-slate-300 font-semibold">{payload[0]?.payload?.subject}</div>
      <div className="text-cyan-400">{(payload[0]?.value as number)?.toFixed(3)}</div>
    </div>
  )
}

export function FeatureRadarChart({ vector, color = '#00d4ff' }: { vector: FeatureVector; color?: string }) {
  const data = (Object.keys(vector) as Array<keyof FeatureVector>).map((key) => ({
    subject: LABELS[key],
    value: vector[key],
    fullMark: 1,
  }))

  return (
    <ResponsiveContainer width="100%" height={260}>
      <RadarChart cx="50%" cy="50%" outerRadius={95} data={data}>
        <PolarGrid stroke="rgba(255,255,255,0.08)" />
        <PolarAngleAxis
          dataKey="subject"
          tick={{ fill: '#64748b', fontSize: 10, fontFamily: 'JetBrains Mono' }}
        />
        <PolarRadiusAxis
          angle={90}
          domain={[0, 1]}
          tick={{ fill: '#334155', fontSize: 9 }}
          tickCount={4}
          axisLine={false}
        />
        <Radar
          name="Feature Vector"
          dataKey="value"
          stroke={color}
          fill={color}
          fillOpacity={0.15}
          strokeWidth={2}
          dot={{ fill: color, r: 3, strokeWidth: 0 }}
        />
        <Tooltip content={<CustomTooltip />} />
      </RadarChart>
    </ResponsiveContainer>
  )
}
