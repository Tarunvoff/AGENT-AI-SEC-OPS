import { useEffect } from 'react'
import { motion } from 'framer-motion'
import { Activity, Cpu, Clock, Wifi, AlertTriangle } from 'lucide-react'
import { useSystemStore } from '@/store/useSystemStore'
import { usePolling } from '@/hooks/usePolling'
import { formatMs, formatNumber, driftStatusClass } from '@/lib/utils'

export function TopBar() {
  const { health, metrics, fetchAll } = useSystemStore()

  usePolling(fetchAll, Number(import.meta.env.VITE_POLLING_INTERVAL) || 30000)

  useEffect(() => { fetchAll() }, [fetchAll])

  const driftClass = driftStatusClass(health?.drift_status ?? 'STABLE')

  return (
    <header className="fixed top-0 left-64 right-0 h-14 z-40 flex items-center justify-between px-6 border-b border-[#1a1f2e] bg-[#070810]/90 backdrop-blur-md">
      {/* Left - System Status */}
      <div className="flex items-center gap-6">
        <div className="flex items-center gap-2">
          <span className={health?.status === 'operational' ? 'status-dot-active' : 'status-dot-error'} />
          <span className="text-xs text-slate-400 uppercase tracking-widest">
            {health?.status === 'operational' ? 'Operational' : health?.status === 'degraded' ? 'Degraded' : 'Offline'}
          </span>
        </div>

        <Separator />

        {/* Model Version */}
        <div className="flex items-center gap-2">
          <Cpu className="w-3.5 h-3.5 text-violet-400" />
          <span className="text-xs text-slate-500">Model</span>
          <span className="text-xs font-mono font-semibold text-violet-400">
            {health?.model_version ?? '—'}
          </span>
        </div>

        <Separator />

        {/* Drift Status */}
        <div className="flex items-center gap-2">
          <Activity className="w-3.5 h-3.5 text-slate-500" />
          <span className="text-xs text-slate-500">Drift</span>
          <span className={`text-xs font-semibold font-mono ${driftClass}`}>
            {health?.drift_status === 'STABLE' ? 'STABLE'
              : health?.drift_status === 'DRIFT_DETECTED' ? 'DETECTED'
              : health?.drift_status === 'CRITICAL_DRIFT' ? 'CRITICAL'
              : '—'}
          </span>
        </div>
      </div>

      {/* Right - Live Metrics */}
      <div className="flex items-center gap-5">
        <Metric
          icon={<Clock className="w-3.5 h-3.5" />}
          label="P95"
          value={metrics ? formatMs(metrics.p95_latency_ms) : '—'}
          color="text-cyan-400"
        />
        <Metric
          icon={<Wifi className="w-3.5 h-3.5" />}
          label="req/min"
          value={metrics ? formatNumber(metrics.requests_per_minute) : '—'}
          color="text-emerald-400"
        />
        <Metric
          icon={<AlertTriangle className="w-3.5 h-3.5" />}
          label="Block Rate"
          value={metrics ? `${(metrics.block_rate * 100).toFixed(1)}%` : '—'}
          color="text-amber-400"
        />

        {/* Live pulse */}
        <div className="flex items-center gap-1.5 pl-5 border-l border-[#1a1f2e]">
          <motion.div
            className="w-2 h-2 rounded-full bg-cyan-400"
            animate={{ opacity: [0.4, 1, 0.4], scale: [0.8, 1.2, 0.8] }}
            transition={{ duration: 2, repeat: Infinity }}
          />
          <span className="text-[10px] text-slate-500 uppercase tracking-widest">Live</span>
        </div>
      </div>
    </header>
  )
}

function Separator() {
  return <div className="w-px h-4 bg-[#1a1f2e]" />
}

function Metric({ icon, label, value, color }: { icon: React.ReactNode; label: string; value: string; color: string }) {
  return (
    <div className="flex items-center gap-1.5">
      <span className="text-slate-600">{icon}</span>
      <span className="text-xs text-slate-600">{label}</span>
      <span className={`text-xs font-mono font-semibold ${color}`}>{value}</span>
    </div>
  )
}
