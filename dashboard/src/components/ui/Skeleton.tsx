import { cn } from '@/lib/utils'

interface SkeletonProps extends React.HTMLAttributes<HTMLDivElement> {
  width?: string | number
  height?: string | number
}

export function Skeleton({ className, width, height, style, ...props }: SkeletonProps) {
  return (
    <div
      className={cn('skeleton', className)}
      style={{ width, height, ...style }}
      {...props}
    />
  )
}

export function CardSkeleton({ rows = 3 }: { rows?: number }) {
  return (
    <div className="glass-card rounded-xl p-5 space-y-4">
      <div className="flex items-center justify-between">
        <Skeleton height={14} width="40%" />
        <Skeleton height={22} width={60} className="rounded-full" />
      </div>
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} height={12} width={`${70 + Math.random() * 25}%`} />
      ))}
    </div>
  )
}

export function MetricSkeleton() {
  return (
    <div className="glass-card rounded-xl p-5">
      <Skeleton height={12} width="50%" className="mb-3" />
      <Skeleton height={36} width="65%" className="mb-2" />
      <Skeleton height={10} width="35%" />
    </div>
  )
}
