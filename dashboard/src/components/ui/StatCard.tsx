import { motion } from 'framer-motion'
import { cn } from '@/lib/utils'
import { useAnimatedCounter } from '@/hooks/useAnimatedCounter'

interface StatCardProps {
  label: string
  value: number
  format?: (n: number) => string
  accent?: 'cyan' | 'violet' | 'emerald' | 'amber' | 'rose'
  icon?: React.ReactNode
  delta?: number
  subtitle?: string
  className?: string
}

const accentConfig = {
  cyan:    { text: 'text-cyan-400',    glow: 'shadow-glow-cyan',    bg: 'bg-cyan-500/10'    },
  violet:  { text: 'text-violet-400',  glow: 'shadow-glow-violet',  bg: 'bg-violet-500/10'  },
  emerald: { text: 'text-emerald-400', glow: 'shadow-glow-emerald', bg: 'bg-emerald-500/10' },
  amber:   { text: 'text-amber-400',   glow: 'shadow-glow-amber',   bg: 'bg-amber-500/10'   },
  rose:    { text: 'text-rose-400',    glow: 'shadow-glow-rose',    bg: 'bg-rose-500/10'    },
}

export function StatCard({ label, value, format, accent = 'cyan', icon, delta, subtitle, className }: StatCardProps) {
  const animated = useAnimatedCounter(Math.round(value), 1200)
  const cfg = accentConfig[accent]

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className={cn('glass-card rounded-xl p-5 relative overflow-hidden', className)}
    >
      {/* Background shimmer */}
      <div className={cn('absolute inset-0 opacity-[0.03] rounded-xl', cfg.bg)} />

      <div className="relative">
        <div className="flex items-start justify-between mb-3">
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wider">{label}</span>
          {icon && (
            <div className={cn('w-8 h-8 rounded-lg flex items-center justify-center', cfg.bg)}>
              <span className={cn('w-4 h-4', cfg.text)}>{icon}</span>
            </div>
          )}
        </div>

        <div className={cn('text-3xl font-bold font-mono counter-value', cfg.text)}>
          {format ? format(animated) : animated.toLocaleString()}
        </div>

        <div className="flex items-center gap-2 mt-1.5">
          {subtitle && <span className="text-xs text-slate-600">{subtitle}</span>}
          {delta !== undefined && (
            <span className={cn('text-xs font-mono font-semibold', delta >= 0 ? 'text-emerald-400' : 'text-rose-400')}>
              {delta >= 0 ? '+' : ''}{(delta * 100).toFixed(1)}%
            </span>
          )}
        </div>
      </div>
    </motion.div>
  )
}
