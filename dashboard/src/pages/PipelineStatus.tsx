import { useState, useEffect, useCallback } from 'react'
import { motion } from 'framer-motion'
import { GitBranch, RefreshCw, Database, Cpu, CheckCircle, AlertTriangle, XCircle, Clock } from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { StatusBadge } from '@/components/ui/Badge'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { CardSkeleton } from '@/components/ui/Skeleton'
import { pipelineService } from '@/api'
import { usePolling } from '@/hooks/usePolling'
import { mockPipelineStatus } from '@/mock/data'
import type { PipelineStatus, PipelineComponent } from '@/types'
import { cn, formatMs, formatRelative, modelStatusColor, formatNumber } from '@/lib/utils'

const PIPELINE_FLOW: string[] = ['e5', 'bge', 'isoforest', 'trajectory', 'fusion']

export default function PipelineStatus() {
  const [status, setStatus]   = useState<PipelineStatus>(mockPipelineStatus)
  const [loading, setLoading] = useState(true)
  const [reloading, setReloading] = useState<string | null>(null)

  const loadStatus = useCallback(() => {
    pipelineService.getStatus().then(setStatus).catch(() => {}).finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadStatus() }, [loadStatus])
  usePolling(loadStatus, 10000)

  const handleReload = async (id: string) => {
    setReloading(id)
    try {
      await pipelineService.reloadComponent(id)
      const updated = await pipelineService.getStatus()
      setStatus(updated)
    } catch { }
    finally { setReloading(null) }
  }

  const overallColor = modelStatusColor(status.overall_status)

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <GitBranch className="w-5 h-5 text-cyan-400" />
          Pipeline Status
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">5-phase inference pipeline health, latency, and FAISS index metrics</p>
      </div>

      {/* Overall + FAISS */}
      <div className="grid grid-cols-4 gap-4 mb-6">
        <Card glow={status.overall_status === 'HEALTHY' ? 'emerald' : 'rose'}>
          <div className="flex items-center gap-3 mb-3">
            <div className={cn('w-10 h-10 rounded-xl flex items-center justify-center', status.overall_status === 'HEALTHY' ? 'bg-emerald-500/10' : 'bg-rose-500/10')}>
              {status.overall_status === 'HEALTHY'
                ? <CheckCircle className="w-5 h-5 text-emerald-400" />
                : <XCircle className="w-5 h-5 text-rose-400" />}
            </div>
            <div>
              <div className="text-xs text-slate-500 uppercase tracking-wider">Overall Status</div>
              <div className="text-lg font-bold font-mono" style={{ color: overallColor }}>
                {status.overall_status}
              </div>
            </div>
          </div>
          <StatusBadge status={status.overall_status} />
        </Card>

        <div className="glass-card rounded-xl p-5">
          <div className="flex items-center gap-2 mb-2">
            <Database className="w-4 h-4 text-violet-400" />
            <span className="text-xs text-slate-500 uppercase tracking-wider">FAISS Index</span>
          </div>
          <div className="text-2xl font-bold font-mono text-violet-400">
            {formatNumber(status.faiss_index_count, true)}
          </div>
          <div className="text-xs text-slate-500 mt-1">{status.faiss_index_size_mb} MB on disk</div>
        </div>

        <div className="glass-card rounded-xl p-5">
          <div className="flex items-center gap-2 mb-2">
            <CheckCircle className="w-4 h-4 text-emerald-400" />
            <span className="text-xs text-slate-500 uppercase tracking-wider">Cache Hits</span>
          </div>
          <div className="text-2xl font-bold font-mono text-emerald-400">
            {formatNumber(status.embedding_cache_hits, true)}
          </div>
          <div className="text-xs text-slate-500 mt-1">
            {((status.embedding_cache_hits / (status.embedding_cache_hits + status.embedding_cache_misses)) * 100).toFixed(1)}% hit rate
          </div>
        </div>

        <div className="glass-card rounded-xl p-5">
          <div className="flex items-center gap-2 mb-2">
            <XCircle className="w-4 h-4 text-amber-400" />
            <span className="text-xs text-slate-500 uppercase tracking-wider">Cache Misses</span>
          </div>
          <div className="text-2xl font-bold font-mono text-amber-400">
            {formatNumber(status.embedding_cache_misses, true)}
          </div>
          <div className="text-xs text-slate-500 mt-1">cold inferences</div>
        </div>
      </div>

      {/* Pipeline Flow Visualization */}
      <Card className="mb-6">
        <CardHeader>
          <CardTitle>Inference Pipeline Flow</CardTitle>
          <span className="text-xs text-slate-500 font-mono">5-phase detection chain</span>
        </CardHeader>

        <div className="flex items-center gap-0 overflow-x-auto pb-2">
          {status.components.map((comp, i) => {
            const color = modelStatusColor(comp.status)
            return (
              <div key={comp.id} className="flex items-center shrink-0">
                <motion.div
                  initial={{ opacity: 0, y: 8 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: i * 0.1 }}
                  className="flex flex-col items-center gap-2"
                >
                  <div
                    className="w-20 h-20 rounded-xl flex flex-col items-center justify-center border gap-1 relative"
                    style={{
                      borderColor: `${color}40`,
                      backgroundColor: `${color}08`,
                      boxShadow: `0 0 16px ${color}20`,
                    }}
                  >
                    <Cpu className="w-5 h-5" style={{ color }} />
                    <span className="text-[9px] font-mono text-slate-400 text-center leading-tight px-1">
                      {comp.name.split('-').slice(0, 2).join('-')}
                    </span>
                    <span className="text-[9px] font-mono font-bold" style={{ color }}>
                      {formatMs(comp.avg_latency_ms)}
                    </span>
                    <div
                      className="absolute -top-1 -right-1 w-3 h-3 rounded-full border-2 border-[#050508]"
                      style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}` }}
                    />
                  </div>
                  <span className="text-[10px] text-slate-600 font-mono">Phase {i + 1}</span>
                </motion.div>

                {i < status.components.length - 1 && (
                  <div className="flex items-center px-2">
                    <div className="w-8 h-px bg-gradient-to-r from-slate-700 to-slate-600" />
                    <div className="w-0 h-0 border-t-2 border-t-transparent border-b-2 border-b-transparent border-l-4 border-l-slate-600" />
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </Card>

      {/* Component Detail Cards */}
      {loading ? (
        <div className="grid grid-cols-3 gap-4">
          {Array.from({ length: 5 }, (_, i) => <CardSkeleton key={i} />)}
        </div>
      ) : (
        <div className="grid grid-cols-3 gap-4">
          {status.components.map((comp) => (
            <ComponentCard
              key={comp.id}
              component={comp}
              reloading={reloading === comp.id}
              onReload={() => handleReload(comp.id)}
            />
          ))}
        </div>
      )}
    </div>
  )
}

// ─── Component Card ───────────────────────────────────────────────────────────
function ComponentCard({ component: c, reloading, onReload }: {
  component: PipelineComponent
  reloading: boolean
  onReload: () => void
}) {
  const color = modelStatusColor(c.status)

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className="glass-card rounded-xl p-5"
      style={{ borderColor: `${color}20` }}
    >
      <div className="flex items-start justify-between mb-3">
        <div>
          <div className="font-semibold text-sm text-white font-mono">{c.name}</div>
          <div className="text-xs text-slate-500 mt-0.5">{c.description}</div>
        </div>
        <StatusBadge status={c.status} />
      </div>

      <div className="space-y-2 mb-4">
        <MetricRow label="Version"      value={c.version}            valueClass="text-slate-300" />
        <MetricRow label="Avg Latency"  value={formatMs(c.avg_latency_ms)} valueClass="text-cyan-400" />
        <MetricRow label="Error Rate"   value={`${(c.error_rate * 100).toFixed(3)}%`} valueClass={c.error_rate > 0.001 ? 'text-amber-400' : 'text-emerald-400'} />
        <MetricRow label="Last Inference" value={formatRelative(c.last_inference)} valueClass="text-slate-400" />
      </div>

      {/* Latency bar */}
      <div className="mb-4">
        <div className="flex justify-between text-[10px] text-slate-600 mb-1">
          <span>Latency</span>
          <span>{formatMs(c.avg_latency_ms)}</span>
        </div>
        <div className="h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
          <motion.div
            className="h-full rounded-full"
            style={{ backgroundColor: color, boxShadow: `0 0 6px ${color}60` }}
            initial={{ width: 0 }}
            animate={{ width: `${Math.min((c.avg_latency_ms / 50) * 100, 100)}%` }}
            transition={{ duration: 0.8 }}
          />
        </div>
      </div>

      <Button
        size="sm"
        variant="ghost"
        loading={reloading}
        icon={<RefreshCw className="w-3.5 h-3.5" />}
        onClick={onReload}
        className="w-full text-xs"
      >
        Reload Component
      </Button>
    </motion.div>
  )
}

function MetricRow({ label, value, valueClass }: { label: string; value: string; valueClass: string }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-slate-500">{label}</span>
      <span className={cn('font-mono font-semibold', valueClass)}>{value}</span>
    </div>
  )
}
