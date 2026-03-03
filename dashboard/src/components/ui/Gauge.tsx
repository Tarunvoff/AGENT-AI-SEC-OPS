import { motion } from 'framer-motion'
import { scoreColor, scoreToTier } from '@/lib/utils'

interface FusionGaugeProps {
  score: number       // 0..1
  size?: number       // px diameter
  label?: string
  showTier?: boolean
}

export function FusionGauge({ score, size = 180, label = 'Fusion Score', showTier = true }: FusionGaugeProps) {
  const clampedScore = Math.max(0, Math.min(1, score))
  const color = scoreColor(clampedScore)
  const tier  = scoreToTier(clampedScore)

  const radius    = (size - 20) / 2
  const cx        = size / 2
  const cy        = size / 2
  const startAngle = 220
  const endAngle   = -40
  const totalArc   = startAngle - endAngle   // 260 deg
  const circumference = 2 * Math.PI * radius
  const arcLength  = (totalArc / 360) * circumference
  const filled     = arcLength * clampedScore

  // Convert polar angle to SVG arc
  function polar(angleDeg: number, r = radius) {
    const rad = ((angleDeg - 90) * Math.PI) / 180
    return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) }
  }

  // Background track arc (220 → -40, going clockwise)
  function describeArc(startDeg: number, endDeg: number) {
    const start = polar(startDeg)
    const end   = polar(endDeg)
    const large = Math.abs(startDeg - endDeg) > 180 ? 1 : 0
    // Go counter-clockwise from 220 to -40
    return `M ${start.x} ${start.y} A ${radius} ${radius} 0 ${large} 0 ${end.x} ${end.y}`
  }

  const trackPath = describeArc(220, -40)   // full arc background
  const fillAngle = 220 - totalArc * clampedScore
  const fillPath  = describeArc(220, fillAngle > -40 ? fillAngle : -40)

  return (
    <div className="flex flex-col items-center gap-2">
      <div className="relative" style={{ width: size, height: size }}>
        <svg width={size} height={size}>
          {/* Track */}
          <path
            d={trackPath}
            fill="none"
            stroke="rgba(255,255,255,0.06)"
            strokeWidth={10}
            strokeLinecap="round"
          />

          {/* Filled arc */}
          <motion.path
            d={trackPath}
            fill="none"
            stroke={color}
            strokeWidth={10}
            strokeLinecap="round"
            strokeDasharray={`${arcLength}`}
            initial={{ strokeDashoffset: arcLength }}
            animate={{ strokeDashoffset: arcLength - filled }}
            transition={{ duration: 1, ease: 'easeOut' }}
            style={{ filter: `drop-shadow(0 0 6px ${color})` }}
          />

          {/* Tick marks */}
          {[0, 0.25, 0.5, 0.75, 1].map((t) => {
            const angle = 220 - totalArc * t
            const inner = polar(angle, radius - 14)
            const outer = polar(angle, radius + 2)
            return (
              <line
                key={t}
                x1={inner.x} y1={inner.y}
                x2={outer.x} y2={outer.y}
                stroke="rgba(255,255,255,0.12)"
                strokeWidth={1.5}
                strokeLinecap="round"
              />
            )
          })}
        </svg>

        {/* Center value */}
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <motion.span
            key={score}
            initial={{ scale: 0.8, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            transition={{ duration: 0.4 }}
            className="text-3xl font-bold font-mono counter-value"
            style={{ color }}
          >
            {(clampedScore * 100).toFixed(0)}
          </motion.span>
          <span className="text-[11px] text-slate-500 mt-0.5">/ 100</span>
          {showTier && (
            <span className="text-[10px] font-mono font-semibold mt-1" style={{ color }}>
              {tier}
            </span>
          )}
        </div>
      </div>

      {label && <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">{label}</span>}
    </div>
  )
}

// ─── Mini inline score bar ────────────────────────────────────────────────────
export function ScoreBar({ score, height = 4 }: { score: number; height?: number }) {
  const color = scoreColor(score)
  return (
    <div className="w-full rounded-full overflow-hidden bg-white/[0.06]" style={{ height }}>
      <motion.div
        className="h-full rounded-full"
        style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}60` }}
        initial={{ width: 0 }}
        animate={{ width: `${score * 100}%` }}
        transition={{ duration: 0.8, ease: 'easeOut' }}
      />
    </div>
  )
}
