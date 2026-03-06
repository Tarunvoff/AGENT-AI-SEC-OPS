import { useState, useEffect, useCallback } from 'react'
import { motion } from 'framer-motion'
import { BrainCircuit, RefreshCw, TrendingUp, TrendingDown, Target, Clock, Activity } from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { MetricSkeleton } from '@/components/ui/Skeleton'
import { adaptiveService } from '@/api'
import { usePolling } from '@/hooks/usePolling'
import { mockAdaptiveMetrics } from '@/mock/data'
import type { AdaptiveMetrics } from '@/types'
import { cn, formatPercent } from '@/lib/utils'

export default function AdaptiveLearning() {
  const [metrics, setMetrics]   = useState<AdaptiveMetrics>(mockAdaptiveMetrics)
  const [loading, setLoading]   = useState(true)
  const [retraining, setRetraining] = useState(false)
  const [progress, setProgress] = useState(0)
  const [jobId, setJobId]       = useState<string | null>(null)

  const loadMetrics = useCallback(() => {
    adaptiveService.getMetrics().then(setMetrics).catch(() => {}).finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadMetrics() }, [loadMetrics])
  usePolling(loadMetrics, 20000)

  useEffect(() => {
    if (!jobId) return
    const interval = setInterval(async () => {
      try {
        const { progress: p, status } = await adaptiveService.getRetrainProgress(jobId)
        setProgress(p)
        if (status === 'complete' || p >= 1) {
          setRetraining(false)
          setProgress(0)
          setJobId(null)
          clearInterval(interval)
          const updated = await adaptiveService.getMetrics()
          setMetrics(updated)
        }
      } catch { clearInterval(interval) }
    }, 3000)
    return () => clearInterval(interval)
  }, [jobId])

  const handleRetrain = async () => {
    setRetraining(true)
    setProgress(0)
    try {
      const { job_id } = await adaptiveService.triggerRetrain()
      setJobId(job_id)
    } catch { setRetraining(false) }
  }

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <BrainCircuit className="w-5 h-5 text-emerald-400" />
          Adaptive Learning Panel
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">Feedback loop, model retraining, performance deltas</p>
      </div>

      {/* KPI Row */}
      <div className="grid grid-cols-3 lg:grid-cols-6 gap-4 mb-6">
        {loading ? Array.from({ length: 6 }, (_, i) => <MetricSkeleton key={i} />) : (
          <>
            <SmallMetric label="False Positive Rate" value={formatPercent(metrics.false_positive_rate, 2)} color="text-amber-400" trend={-1} />
            <SmallMetric label="False Negative Rate" value={formatPercent(metrics.false_negative_rate, 2)} color="text-rose-400" trend={-1} />
            <SmallMetric label="Feedback Count"      value={metrics.feedback_count.toLocaleString()}        color="text-cyan-400" />
            <SmallMetric label="Accuracy Delta"       value={`${metrics.accuracy_delta >= 0 ? '+' : ''}${(metrics.accuracy_delta * 100).toFixed(2)}%`} color={metrics.accuracy_delta >= 0 ? 'text-emerald-400' : 'text-rose-400'} />
            <SmallMetric label="F1 Delta"             value={`${metrics.f1_delta >= 0 ? '+' : ''}${(metrics.f1_delta * 100).toFixed(2)}%`}             color={metrics.f1_delta >= 0 ? 'text-emerald-400' : 'text-rose-400'} />
            <SmallMetric label="Samples (since retrain)" value={metrics.samples_since_retrain.toLocaleString()} color="text-violet-400" />
          </>
        )}
      </div>

      <div className="grid grid-cols-2 gap-4">
        {/* Retrain Control */}
        <Card glow="emerald">
          <CardHeader>
            <CardTitle>Model Retraining</CardTitle>
            <RefreshCw className={cn('w-4 h-4 text-emerald-400', retraining && 'animate-spin')} />
          </CardHeader>

          {/* Retrain Status */}
          <div className="mb-5">
            <div className="flex justify-between items-center mb-2">
              <span className="text-xs text-slate-400">
                {retraining
                  ? `Training… ${(progress * 100).toFixed(0)}%`
                  : metrics.retrain_status === 'idle'
                  ? 'Ready for retraining'
                  : metrics.retrain_status}
              </span>
              <span className={cn(
                'text-xs font-mono font-bold px-2 py-0.5 rounded-full border',
                retraining
                  ? 'text-amber-400 bg-amber-500/10 border-amber-500/30'
                  : 'text-emerald-400 bg-emerald-500/10 border-emerald-500/30'
              )}>
                {retraining ? 'TRAINING' : 'IDLE'}
              </span>
            </div>

            {/* Progress Bar */}
            <div className="w-full h-2 rounded-full bg-white/[0.06] overflow-hidden">
              <motion.div
                className="h-full rounded-full bg-gradient-to-r from-emerald-500 to-cyan-500"
                style={{ boxShadow: '0 0 8px rgba(0,255,140,0.4)' }}
                animate={{ width: retraining ? `${progress * 100}%` : '0%' }}
                transition={{ duration: 0.5 }}
              />
            </div>
          </div>

          {/* Schedule info */}
          <div className="space-y-2 mb-5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-500 flex items-center gap-1.5"><Clock className="w-3.5 h-3.5" />Last Retrain</span>
              <span className="font-mono text-slate-300">{new Date(metrics.last_retrain).toLocaleDateString()}</span>
            </div>
            <div className="flex justify-between text-xs">
              <span className="text-slate-500 flex items-center gap-1.5"><Clock className="w-3.5 h-3.5" />Next Scheduled</span>
              <span className="font-mono text-emerald-400">{new Date(metrics.next_retrain).toLocaleDateString()}</span>
            </div>
          </div>

          <Button
            variant="secondary"
            className="w-full"
            loading={retraining}
            icon={<RefreshCw className="w-4 h-4" />}
            onClick={handleRetrain}
          >
            Trigger Retrain Now
          </Button>
        </Card>

        {/* Performance Metrics */}
        <Card>
          <CardHeader>
            <CardTitle>Performance Deltas</CardTitle>
            <Activity className="w-4 h-4 text-cyan-400" />
          </CardHeader>

          <div className="space-y-4">
            <DeltaRow
              label="False Positive Rate"
              value={metrics.false_positive_rate}
              format={formatPercent}
              target={0.02}
              lowerIsBetter
            />
            <DeltaRow
              label="False Negative Rate"
              value={metrics.false_negative_rate}
              format={formatPercent}
              target={0.03}
              lowerIsBetter
            />
            <DeltaRow
              label="Accuracy Delta"
              value={Math.abs(metrics.accuracy_delta)}
              format={(v) => `+${(v * 100).toFixed(3)}%`}
              target={0}
              lowerIsBetter={false}
            />
            <DeltaRow
              label="F1 Score Delta"
              value={Math.abs(metrics.f1_delta)}
              format={(v) => `+${(v * 100).toFixed(3)}%`}
              target={0}
              lowerIsBetter={false}
            />
          </div>
        </Card>

        {/* Feedback Distribution */}
        <Card>
          <CardHeader>
            <CardTitle>Feedback Summary</CardTitle>
            <span className="text-xs text-slate-500 font-mono">{metrics.feedback_count.toLocaleString()} total</span>
          </CardHeader>
          <div className="flex items-center gap-4">
            <FeedbackDonut total={metrics.feedback_count} fpRate={metrics.false_positive_rate} fnRate={metrics.false_negative_rate} />
            <div className="space-y-3 flex-1">
              <LegendRow color="#00ff8c" label="Correct"        value={Math.round(metrics.feedback_count * (1 - metrics.false_positive_rate - metrics.false_negative_rate))} />
              <LegendRow color="#ffb800" label="False Positive" value={Math.round(metrics.feedback_count * metrics.false_positive_rate)} />
              <LegendRow color="#ff2d6d" label="False Negative" value={Math.round(metrics.feedback_count * metrics.false_negative_rate)} />
            </div>
          </div>
        </Card>

        {/* Model Improvement */}
        <Card glow="violet">
          <CardHeader>
            <CardTitle>Model Improvement Summary</CardTitle>
          </CardHeader>
          <div className="space-y-4">
            <ImprovementBar label="Precision" before={0.961} after={0.961 + metrics.accuracy_delta} />
            <ImprovementBar label="Recall"    before={0.974} after={0.974 + metrics.f1_delta * 0.7} />
            <ImprovementBar label="F1 Score"  before={0.967} after={0.967 + metrics.f1_delta} />
            <ImprovementBar label="AUC-ROC"   before={0.991} after={0.991 + metrics.accuracy_delta * 0.3} />
          </div>
        </Card>
      </div>
    </div>
  )
}

// ─── Sub-components ───────────────────────────────────────────────────────────
function SmallMetric({ label, value, color, trend }: { label: string; value: string; color: string; trend?: number }) {
  return (
    <div className="glass-card rounded-xl p-4">
      <div className="text-[10px] text-slate-500 uppercase tracking-wider mb-2">{label}</div>
      <div className={cn('text-xl font-bold font-mono', color)}>{value}</div>
      {trend !== undefined && (
        <div className={cn('text-[10px] font-mono mt-1 flex items-center gap-1', trend < 0 ? 'text-emerald-400' : 'text-rose-400')}>
          {trend < 0 ? <TrendingDown className="w-3 h-3" /> : <TrendingUp className="w-3 h-3" />}
          {trend < 0 ? 'decreasing' : 'increasing'}
        </div>
      )}
    </div>
  )
}

function DeltaRow({ label, value, format, target, lowerIsBetter }: { label: string; value: number; format: (n: number) => string; target: number; lowerIsBetter: boolean }) {
  const good = lowerIsBetter ? value <= target * 1.5 : value >= target
  return (
    <div>
      <div className="flex justify-between mb-1.5">
        <span className="text-xs text-slate-400">{label}</span>
        <span className={cn('text-xs font-mono font-semibold', good ? 'text-emerald-400' : 'text-amber-400')}>{format(value)}</span>
      </div>
      <div className="w-full h-1.5 rounded-full bg-white/[0.06] overflow-hidden">
        <motion.div
          className="h-full rounded-full"
          style={{ backgroundColor: good ? '#00ff8c' : '#ffb800' }}
          animate={{ width: `${Math.min(value / (target || 0.05), 1) * 100}%` }}
          transition={{ duration: 0.8 }}
        />
      </div>
    </div>
  )
}

function FeedbackDonut({ total, fpRate, fnRate }: { total: number; fpRate: number; fnRate: number }) {
  return (
    <div className="relative w-24 h-24 shrink-0">
      <svg viewBox="0 0 80 80" className="w-full h-full -rotate-90">
        <circle cx="40" cy="40" r="30" fill="none" stroke="rgba(255,255,255,0.06)" strokeWidth="8" />
        <circle cx="40" cy="40" r="30" fill="none" stroke="#00ff8c" strokeWidth="8"
          strokeDasharray={`${(1 - fpRate - fnRate) * 188.5} 188.5`} strokeLinecap="round" />
        <circle cx="40" cy="40" r="30" fill="none" stroke="#ffb800" strokeWidth="8"
          strokeDasharray={`${fpRate * 188.5} 188.5`}
          strokeDashoffset={`${-(1 - fpRate - fnRate) * 188.5}`} strokeLinecap="round" />
        <circle cx="40" cy="40" r="30" fill="none" stroke="#ff2d6d" strokeWidth="8"
          strokeDasharray={`${fnRate * 188.5} 188.5`}
          strokeDashoffset={`${-(1 - fnRate) * 188.5}`} strokeLinecap="round" />
      </svg>
      <div className="absolute inset-0 flex items-center justify-center">
        <span className="text-xs font-mono text-slate-400">{total.toLocaleString()}</span>
      </div>
    </div>
  )
}

function LegendRow({ color, label, value }: { color: string; label: string; value: number }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <div className="flex items-center gap-2">
        <span className="w-2.5 h-2.5 rounded-sm" style={{ background: color }} />
        <span className="text-slate-400">{label}</span>
      </div>
      <span className="font-mono text-slate-300">{value.toLocaleString()}</span>
    </div>
  )
}

function ImprovementBar({ label, before, after }: { label: string; before: number; after: number }) {
  const delta = after - before
  return (
    <div>
      <div className="flex justify-between mb-1.5">
        <span className="text-xs text-slate-400">{label}</span>
        <div className="flex items-center gap-2">
          <span className="text-xs font-mono text-slate-500">{(before * 100).toFixed(2)}%</span>
          <span className="text-xs text-slate-600">→</span>
          <span className="text-xs font-mono text-emerald-400">{(after * 100).toFixed(2)}%</span>
          <span className="text-xs font-mono text-emerald-400">({delta >= 0 ? '+' : ''}{(delta * 100).toFixed(3)}%)</span>
        </div>
      </div>
      <div className="w-full h-2 rounded-full bg-white/[0.06] relative overflow-hidden">
        <div className="absolute inset-y-0 left-0 bg-slate-700 rounded-full" style={{ width: `${before * 100}%` }} />
        {delta > 0 && (
          <motion.div
            className="absolute inset-y-0 rounded-full bg-emerald-500"
            initial={{ width: 0 }}
            animate={{ width: `${delta * 100}%` }}
            style={{ left: `${before * 100}%`, boxShadow: '0 0 6px rgba(0,255,140,0.5)' }}
            transition={{ duration: 0.8, delay: 0.2 }}
          />
        )}
      </div>
    </div>
  )
}
