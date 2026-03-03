import { forwardRef } from 'react'
import { cn } from '@/lib/utils'

interface CardProps extends React.HTMLAttributes<HTMLDivElement> {
  glow?: 'cyan' | 'violet' | 'emerald' | 'amber' | 'rose' | 'none'
  padding?: 'none' | 'sm' | 'md' | 'lg'
}

const glowMap = {
  cyan:    'border-glow-cyan',
  violet:  'border-glow-violet',
  emerald: 'border-glow-emerald',
  amber:   'border-glow-amber',
  rose:    'border-glow-rose',
  none:    '',
}

const padMap = {
  none: '',
  sm:   'p-3',
  md:   'p-5',
  lg:   'p-6',
}

export const Card = forwardRef<HTMLDivElement, CardProps>(
  ({ className, glow = 'none', padding = 'md', children, ...props }, ref) => (
    <div
      ref={ref}
      className={cn(
        'glass-card rounded-xl',
        glowMap[glow],
        padMap[padding],
        className
      )}
      {...props}
    >
      {children}
    </div>
  )
)
Card.displayName = 'Card'

export function CardHeader({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div className={cn('flex items-center justify-between mb-4', className)} {...props}>
      {children}
    </div>
  )
}

export function CardTitle({ className, children, ...props }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <h3 className={cn('text-sm font-semibold text-slate-300 uppercase tracking-wider', className)} {...props}>
      {children}
    </h3>
  )
}
