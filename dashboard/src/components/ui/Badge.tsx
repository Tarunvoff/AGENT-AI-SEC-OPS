import { cn, tierClass } from '@/lib/utils'
import type { ThreatTier } from '@/types'

interface TierBadgeProps {
  tier: ThreatTier
  size?: 'sm' | 'md' | 'lg'
  pulse?: boolean
}

const sizes = {
  sm:  'text-[10px] px-2 py-0.5 font-semibold',
  md:  'text-xs px-3 py-1 font-bold',
  lg:  'text-sm px-4 py-1.5 font-bold tracking-wide',
}

export function TierBadge({ tier, size = 'md', pulse = false }: TierBadgeProps) {
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-md border font-mono uppercase tracking-widest',
        tierClass(tier),
        sizes[size],
        pulse && 'animate-pulse-slow'
      )}
    >
      <span className="w-1.5 h-1.5 rounded-full bg-current opacity-80" />
      {tier}
    </span>
  )
}

interface ActionBadgeProps {
  action: 'BLOCK' | 'ESCALATE' | 'MONITOR' | 'ALLOW'
}

const actionStyles: Record<string, string> = {
  BLOCK:    'bg-rose-500/10 border-rose-500/40 text-rose-400',
  ESCALATE: 'bg-amber-500/10 border-amber-500/40 text-amber-400',
  MONITOR:  'bg-cyan-500/10 border-cyan-500/40 text-cyan-400',
  ALLOW:    'bg-emerald-500/10 border-emerald-500/40 text-emerald-400',
}

export function ActionBadge({ action }: ActionBadgeProps) {
  return (
    <span className={cn(
      'inline-flex items-center gap-1.5 text-xs font-mono font-bold px-3 py-1 rounded-md border uppercase tracking-wider',
      actionStyles[action]
    )}>
      {action}
    </span>
  )
}

interface StatusBadgeProps {
  status: 'HEALTHY' | 'LOADING' | 'DEGRADED' | 'OFFLINE'
}

const statusStyles: Record<string, string> = {
  HEALTHY:  'bg-emerald-500/10 border-emerald-500/30 text-emerald-400',
  LOADING:  'bg-amber-500/10 border-amber-500/30 text-amber-400',
  DEGRADED: 'bg-orange-500/10 border-orange-500/30 text-orange-400',
  OFFLINE:  'bg-rose-500/10 border-rose-500/30 text-rose-400',
}

export function StatusBadge({ status }: StatusBadgeProps) {
  return (
    <span className={cn(
      'inline-flex items-center gap-1.5 text-[10px] font-mono font-semibold px-2.5 py-0.5 rounded-full border uppercase tracking-wider',
      statusStyles[status]
    )}>
      <span className={cn('w-1.5 h-1.5 rounded-full bg-current', status === 'HEALTHY' && 'animate-pulse')} />
      {status}
    </span>
  )
}
