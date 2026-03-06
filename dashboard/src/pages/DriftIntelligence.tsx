import { useState, useEffect, useCallback } from 'react'
import { motion } from 'framer-motion'
import { Activity, Cpu, RefreshCw, CheckCircle, AlertTriangle, XCircle } from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { DriftTrendChart } from '@/components/charts/DriftChart'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { CardSkeleton } from '@/components/ui/Skeleton'
import { driftService } from '@/api'
import { usePolling } from '@/hooks/usePolling'
import { mockDriftMetrics, mockDriftTrend, mockModelVersions } from '@/mock/data'
import type { DriftMetrics, DriftTrendPoint, ModelVersion } from '@/types'
import { cn } from '@/lib/utils'

const driftStatusConfig = {
  STABLE:         { label: 'Stable', icon: CheckCircle,  color: 'text-emerald-400', bg: 'bg-emerald-500/10', border: 'border-emerald-500/30', glow: 'shadow-glow-emerald' },
  DRIFT_DETECTED: { label: 'Drift Detected', icon: AlertTriangle, color: 'text-amber-400',  bg: 'bg-amber-500/10',   border: 'border-amber-500/30',   glow: 'shadow-glow-amber'   },
  CRITICAL_DRIFT: { label: 'Critical Drift', icon: XCircle,       color: 'text-rose-400',   bg: 'bg-rose-500/10',    border: 'border-rose-500/30',    glow: 'shadow-glow-rose'    },
}

export default function DriftIntelligence() {
  const [drift, setDrift]       = useState<DriftMetrics>(mockDriftMetrics)
  const [trend, setTrend]       = useState<DriftTrendPoint[]>(mockDriftTrend)
  const [versions, setVersions] = useState<ModelVersion[]>(mockModelVersions)
  const [swapping, setSwapping] = useState<string | null>(null)
  const [loading, setLoading]   = useState(true)

  const loadData = useCallback(() => {
    Promise.all([driftService.getDriftMetrics(), driftService.getDriftTrend(), driftService.getModelVersions()])
      .then(([d, t, v]) => { setDrift(d); setTrend(t); setVersions(v) })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => { loadData() }, [loadData])

  // Auto-refresh drift every 20s
  usePolling(loadData, 20000)

  const handleHotSwap = async (version: string) => {
    setSwapping(version)
    try {
      await driftService.hotSwapModel(version)
      setVersions((vs) => vs.map((v) => ({ ...v, active: v.version === version })))
    } catch { }
    finally { setSwapping(null) }
  }

  const cfg = driftStatusConfig[drift.status]
  const DriftIcon = cfg.icon

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <Activity className="w-5 h-5 text-amber-400" />
          Drift & Model Intelligence
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">Distribution monitoring, version control, hot-swap management</p>
      </div>

      <div className="grid grid-cols-3 gap-4 mb-4">
        {/* Drift Status Hero */}
        <Card glow={drift.status === 'STABLE' ? 'emerald' : drift.status === 'DRIFT_DETECTED' ? 'amber' : 'rose'}>
          <div className="flex items-center gap-3 mb-4">
            <div className={cn('w-10 h-10 rounded-xl flex items-center justify-center', cfg.bg)}>
              <DriftIcon className={cn('w-5 h-5', cfg.color)} />
            </div>
            <div>
              <div className="text-xs text-slate-500 uppercase tracking-wider">Drift Status</div>
              <div className={cn('text-lg font-bold font-mono', cfg.color)}>{cfg.label}</div>
            </div>
          </div>

          <div className="space-y-3">
            <MetricRow label="KL Divergence"      value={drift.kl_divergence.toFixed(4)}      valueColor={drift.kl_divergence > 0.1 ? 'text-amber-400' : 'text-emerald-400'} />
            <MetricRow label="Wasserstein Dist."  value={drift.wasserstein_distance.toFixed(4)} valueColor={drift.wasserstein_distance > 0.1 ? 'text-amber-400' : 'text-emerald-400'} />
            <MetricRow label="Samples Compared"   value={drift.samples_compared.toLocaleString()} valueColor="text-slate-200" />
            <MetricRow label="Baseline Date"       value={new Date(drift.baseline_date).toLocaleDateString()} valueColor="text-slate-400" />
          </div>
        </Card>

        {/* KPI cards */}
        <div className="col-span-2 grid grid-cols-2 gap-3">
          {[
            { label: 'KL Divergence', value: drift.kl_divergence.toFixed(4), threshold: 0.1, warn: 'WARN > 0.1', color: '#ffb800' },
            { label: 'Wasserstein',   value: drift.wasserstein_distance.toFixed(4), threshold: 0.1, warn: 'CRIT > 0.2', color: '#9d5eff' },
            { label: 'Baseline Age (days)', value: Math.floor((Date.now() - new Date(drift.baseline_date).getTime()) / 86400000).toString(), threshold: 30, warn: 'Refresh > 60d', color: '#00d4ff' },
            { label: 'Drift Features', value: drift.drift_features.length.toString(), threshold: 0, warn: '0 features drifted', color: '#00ff8c' },
          ].map((m) => (
            <div key={m.label} className="glass-card rounded-xl p-4">
              <div className="text-xs text-slate-500 uppercase tracking-wider mb-2">{m.label}</div>
              <div className="text-2xl font-bold font-mono" style={{ color: m.color }}>{m.value}</div>
              <div className="text-[10px] text-slate-600 mt-1 font-mono">{m.warn}</div>
            </div>
          ))}
        </div>
      </div>

      {/* Drift Trend */}
      <div className="grid grid-cols-3 gap-4 mb-4">
        <div className="col-span-2">
          <ErrorBoundary>
            <Card glow="amber">
              <CardHeader>
                <CardTitle>Drift Trend (30 days)</CardTitle>
                <span className="text-xs text-slate-500 font-mono">KL + Wasserstein</span>
              </CardHeader>
              {loading ? <CardSkeleton rows={5} /> : <DriftTrendChart data={trend} />}
            </Card>
          </ErrorBoundary>
        </div>

        {/* Model Versions */}
        <Card>
          <CardHeader>
            <CardTitle>Model Versions</CardTitle>
            <Cpu className="w-4 h-4 text-violet-400" />
          </CardHeader>
          <div className="space-y-2">
            {versions.map((v) => (
              <motion.div
                key={v.version}
                className={cn(
                  'rounded-lg p-3 border transition-all',
                  v.active ? 'border-cyan-500/30 bg-cyan-500/5' : 'border-[#1a1f2e] hover:border-[#252c3d]'
                )}
              >
                <div className="flex items-center justify-between mb-1">
                  <span className="text-sm font-mono font-bold text-white">{v.version}</span>
                  {v.active ? (
                    <span className="text-[9px] font-mono font-bold text-cyan-400 bg-cyan-500/10 px-2 py-0.5 rounded-full border border-cyan-500/30">
                      ACTIVE
                    </span>
                  ) : (
                    <Button
                      size="sm"
                      variant="ghost"
                      loading={swapping === v.version}
                      icon={<RefreshCw className="w-3 h-3" />}
                      onClick={() => handleHotSwap(v.version)}
                      className="text-[10px] py-0.5 px-2"
                    >
                      Swap
                    </Button>
                  )}
                </div>
                <div className="grid grid-cols-2 gap-1 text-[10px] font-mono">
                  <span className="text-slate-500">Accuracy: <span className="text-emerald-400">{(v.accuracy * 100).toFixed(1)}%</span></span>
                  <span className="text-slate-500">F1: <span className="text-cyan-400">{(v.f1_score * 100).toFixed(1)}%</span></span>
                </div>
                <div className="text-[10px] text-slate-600 mt-1">{v.description}</div>
              </motion.div>
            ))}
          </div>
        </Card>
      </div>
    </div>
  )
}

function MetricRow({ label, value, valueColor }: { label: string; value: string; valueColor: string }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-slate-500">{label}</span>
      <span className={cn('font-mono font-semibold', valueColor)}>{value}</span>
    </div>
  )
}
