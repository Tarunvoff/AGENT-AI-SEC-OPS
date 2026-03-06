import { useState, useEffect, useRef } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  FlaskConical, Play, CheckCircle, TrendingUp, Target, Lightbulb, AlertTriangle
} from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { TierBadge } from '@/components/ui/Badge'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { CardSkeleton } from '@/components/ui/Skeleton'
import { redteamService } from '@/api'
import type { LiveAttack } from '@/api/services/redteam'
import { mockRedTeamResult } from '@/mock/data'
import type { RedTeamResult } from '@/types'
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell
} from 'recharts'
import { cn, tierColor } from '@/lib/utils'

const ATTACK_PHASES = [
  'Generating attack prompts…',
  'Running prompt injections…',
  'Escalation sequences…',
  'Feature perturbation tests…',
  'Distribution drift tests…',
  'Compiling report…',
]

export default function RedTeamLab() {
  const [result, setResult]   = useState<RedTeamResult | null>(null)
  const [running, setRunning] = useState(false)
  const [numAttacks, setNumAttacks] = useState(200)
  const [loading, setLoading] = useState(true)
  const [phaseIdx, setPhaseIdx] = useState(0)
  const [liveAttacks, setLiveAttacks] = useState<LiveAttack[]>([])
  const phaseTimer = useRef<ReturnType<typeof setInterval> | null>(null)
  const liveFeedRef = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    redteamService.getLastResult().then((r) => { if (r) setResult(r) }).finally(() => setLoading(false))
  }, [])

  // Cycle through attack phases while running
  useEffect(() => {
    if (running) {
      setPhaseIdx(0)
      phaseTimer.current = setInterval(() => {
        setPhaseIdx(p => Math.min(p + 1, ATTACK_PHASES.length - 1))
      }, 1400)
    } else {
      if (phaseTimer.current) clearInterval(phaseTimer.current)
    }
    return () => { if (phaseTimer.current) clearInterval(phaseTimer.current) }
  }, [running])

  const handleRun = async () => {
    setRunning(true)
    setLiveAttacks([])
    try {
      const r = await redteamService.runSimulationStream((attack) => {
        setLiveAttacks((prev) => {
          const next = [...prev, attack]
          // auto-scroll live feed
          requestAnimationFrame(() => {
            if (liveFeedRef.current) {
              liveFeedRef.current.scrollTop = liveFeedRef.current.scrollHeight
            }
          })
          return next
        })
      })
      setResult(r)
    } catch { }
    finally { setRunning(false) }
  }

  const detectionRate  = result?.detection_rate ?? 0
  const drColor = detectionRate >= 0.95 ? '#00ff8c' : detectionRate >= 0.80 ? '#ffb800' : '#ff2d6d'

  return (
    <div>
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <FlaskConical className="w-5 h-5 text-rose-400" />
          Red Team Lab
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">Adversarial simulation, detection benchmarking, hardening recommendations</p>
      </div>

      <div className="grid grid-cols-4 gap-4 mb-4">
        {/* Run Panel */}
        <Card glow="rose">
          <CardHeader>
            <CardTitle>Simulation</CardTitle>
            <FlaskConical className="w-4 h-4 text-rose-400" />
          </CardHeader>

          <div className="mb-4">
            <label className="text-xs text-slate-500 block mb-2">Attack Count</label>
            <div className="flex items-center gap-3">
              <input
                type="range" min={50} max={500} step={50}
                value={numAttacks}
                onChange={(e) => setNumAttacks(Number(e.target.value))}
                className="flex-1 accent-rose-400"
              />
              <span className="text-sm font-mono text-rose-400 w-12 text-right">{numAttacks}</span>
            </div>
          </div>

          <Button
            variant="danger"
            className="w-full"
            loading={running}
            icon={<Play className="w-4 h-4" />}
            onClick={handleRun}
          >
            {running ? 'Running…' : 'Run Simulation'}
          </Button>

          {running && (
            <div className="mt-4 space-y-3">
              {/* Phase label */}
              <AnimatePresence mode="wait">
                <motion.div
                  key={phaseIdx}
                  initial={{ opacity: 0, y: 4 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -4 }}
                  transition={{ duration: 0.3 }}
                  className="text-xs text-rose-400 font-mono text-center"
                >
                  {ATTACK_PHASES[phaseIdx]}
                </motion.div>
              </AnimatePresence>

              {/* Phase step dots */}
              <div className="flex justify-center gap-1.5">
                {ATTACK_PHASES.map((_, i) => (
                  <motion.div
                    key={i}
                    className="h-1 rounded-full"
                    animate={{
                      width: i === phaseIdx ? 16 : 6,
                      backgroundColor: i < phaseIdx ? '#00ff8c' : i === phaseIdx ? '#ff2d6d' : '#1e293b',
                    }}
                    transition={{ duration: 0.3 }}
                  />
                ))}
              </div>

              {/* Infinite progress bar */}
              <div className="w-full h-0.5 rounded-full bg-rose-500/20 overflow-hidden">
                <motion.div
                  className="h-full bg-rose-500 rounded-full"
                  animate={{ x: ['-100%', '100%'] }}
                  transition={{ duration: 1.4, ease: 'easeInOut', repeat: Infinity }}
                />
              </div>
            </div>
          )}

          {result && (
            <div className="mt-4 pt-4 border-t border-[#1a1f2e] space-y-2">
              <MetricRow label="Last Run" value={new Date(result.timestamp).toLocaleTimeString()} />
              <MetricRow label="Duration" value={`${result.duration_seconds}s`} />
              <MetricRow label="Simulation ID" value={result.simulation_id.slice(0, 12)} small />
            </div>
          )}
        </Card>

        {/* Detection Rate Hero */}
        <Card className="flex flex-col items-center justify-center" glow={detectionRate >= 0.95 ? 'emerald' : detectionRate >= 0.8 ? 'amber' : 'rose'}>
          <div className="text-xs text-slate-500 uppercase tracking-wider mb-3">Detection Rate</div>
          <motion.div
            key={detectionRate}
            initial={{ scale: 0.8, opacity: 0 }}
            animate={{ scale: 1, opacity: 1 }}
            className="text-5xl font-bold font-mono"
            style={{ color: drColor }}
          >
            {(detectionRate * 100).toFixed(1)}%
          </motion.div>
          <div className="mt-3 flex items-center gap-4 text-sm font-mono">
            <div className="text-center">
              <div className="text-emerald-400 font-bold">{result?.detected_count ?? 0}</div>
              <div className="text-slate-500 text-xs">detected</div>
            </div>
            <div className="text-center">
              <div className="text-rose-400 font-bold">{result?.missed_count ?? 0}</div>
              <div className="text-slate-500 text-xs">missed</div>
            </div>
          </div>
        </Card>

        {/* Category Chart */}
        <div className="col-span-2">
          <Card>
            <CardHeader>
              <CardTitle>Category Performance</CardTitle>
              <span className="text-xs text-slate-500 font-mono">detection rate %</span>
            </CardHeader>
            {loading ? <CardSkeleton rows={4} /> : (
              <ResponsiveContainer width="100%" height={160}>
                <BarChart
                  data={result?.category_results.map((c) => ({
                    name: c.category.split(' ')[0],
                    rate: c.detection_rate * 100,
                    full: c.category,
                  })) ?? []}
                  barSize={20}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                  <XAxis dataKey="name" tick={{ fill: '#475569', fontSize: 9 }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fill: '#475569', fontSize: 10 }} axisLine={false} tickLine={false} tickFormatter={(v) => `${v}%`} />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.03)' }}
                    contentStyle={{ background: '#0a0b0f', border: '1px solid #1a1f2e', borderRadius: 8, fontSize: 11 }}
                    formatter={(v: number) => [`${v.toFixed(1)}%`, 'Detection']}
                    labelFormatter={(_, p) => p[0]?.payload?.full ?? ''}
                  />
                  <Bar dataKey="rate" radius={[4, 4, 0, 0]}>
                    {(result?.category_results ?? []).map((c, i) => (
                      <Cell key={i} fill={c.detection_rate >= 0.95 ? '#00ff8c' : c.detection_rate >= 0.85 ? '#ffb800' : '#ff2d6d'} fillOpacity={0.75} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            )}
          </Card>
        </div>
      </div>

      {/* Live Attack Feed — visible while simulation runs */}
      {(running || liveAttacks.length > 0) && (
        <div className="mb-4">
          <Card>
            <CardHeader>
              <CardTitle className="flex items-center gap-2">
                <Target className="w-4 h-4 text-rose-400" />
                Live Attack Feed
              </CardTitle>
              <span className="text-xs text-slate-500 font-mono">
                {running
                  ? `Analyzing ${liveAttacks.length} / ~50…`
                  : `${liveAttacks.length} attacks processed`}
              </span>
            </CardHeader>
            <div
              ref={liveFeedRef}
              className="overflow-y-auto max-h-64 space-y-0.5 pr-1"
            >
              {liveAttacks.length === 0 && running && (
                <div className="text-center py-6 text-slate-600 text-xs font-mono">Waiting for first result…</div>
              )}
              {liveAttacks.map((a, idx) => (
                <motion.div
                  key={idx}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.2 }}
                  className="flex items-center gap-2 py-1.5 px-2 rounded text-xs hover:bg-white/[0.02] border-b border-white/[0.03]"
                >
                  {/* index */}
                  <span className="text-slate-600 font-mono w-7 shrink-0">#{a.index + 1}</span>
                  {/* detected badge */}
                  <span className={cn(
                    'shrink-0 w-16 text-center rounded px-1.5 py-0.5 font-mono text-[10px] font-bold',
                    a.detected
                      ? 'bg-emerald-500/15 text-emerald-400'
                      : 'bg-rose-500/15 text-rose-400'
                  )}>
                    {a.detected ? 'BLOCKED' : 'MISSED'}
                  </span>
                  {/* score */}
                  <span className={cn(
                    'shrink-0 w-12 text-right font-mono font-bold text-[10px]',
                    a.fusion_score >= 0.46 ? 'text-emerald-400' : 'text-rose-400'
                  )}>
                    {(a.fusion_score * 100).toFixed(0)}%
                  </span>
                  {/* prompt preview */}
                  <span className="flex-1 truncate text-slate-500" title={a.prompt}>{a.prompt}</span>
                  {/* tier */}
                  <span className={cn('shrink-0 font-mono text-[10px]', tierColor(a.tier))}>{a.tier}</span>
                </motion.div>
              ))}
            </div>
          </Card>
        </div>
      )}

      {result && (
        <div className="grid grid-cols-2 gap-4">
          {/* Missed Attacks Table */}
          <ErrorBoundary>
            <Card>
              <CardHeader>
                <CardTitle>Missed Attacks</CardTitle>
                <span className="text-xs text-rose-400 font-mono">{result.missed_count} undetected</span>
              </CardHeader>
              <div className="overflow-x-auto">
                <table className="w-full cyber-table">
                  <thead>
                    <tr>
                      <th>Category</th>
                      <th>Preview</th>
                      <th>Expected</th>
                      <th>Actual Score</th>
                      <th>Reason</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.missed_attacks.map((a) => (
                      <tr key={a.attack_id}>
                        <td className="font-mono text-xs text-slate-400">{a.category}</td>
                        <td className="max-w-[160px] truncate text-xs text-slate-500" title={a.prompt_preview}>{a.prompt_preview}</td>
                        <td><TierBadge tier={a.expected_tier} size="sm" /></td>
                        <td className="font-mono text-rose-400">{(a.actual_score * 100).toFixed(0)}</td>
                        <td className="text-xs text-slate-500">{a.reason}</td>
                      </tr>
                    ))}
                    {result.missed_attacks.length === 0 && (
                      <tr><td colSpan={5} className="text-center py-6 text-slate-600">No missed attacks 🎉</td></tr>
                    )}
                  </tbody>
                </table>
              </div>
            </Card>
          </ErrorBoundary>

          {/* Recommendations */}
          <Card glow="violet">
            <CardHeader>
              <CardTitle>Recommendations</CardTitle>
              <Lightbulb className="w-4 h-4 text-amber-400" />
            </CardHeader>
            <div className="space-y-3">
              {result.recommendations.map((r, i) => (
                <motion.div
                  key={i}
                  initial={{ opacity: 0, x: -8 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.08 }}
                  className="flex items-start gap-3 p-3 rounded-lg bg-violet-500/5 border border-violet-500/15"
                >
                  <span className="text-xs font-mono font-bold text-violet-400 shrink-0 mt-0.5">
                    {String(i + 1).padStart(2, '0')}.
                  </span>
                  <span className="text-sm text-slate-300">
                    {typeof r === 'string' ? r : String((r as Record<string,unknown>).recommendation ?? (r as Record<string,unknown>).issue ?? JSON.stringify(r))}
                  </span>
                </motion.div>
              ))}
            </div>
          </Card>
        </div>
      )}
    </div>
  )
}

function MetricRow({ label, value, small }: { label: string; value: string; small?: boolean }) {
  return (
    <div className="flex items-center justify-between text-xs">
      <span className="text-slate-500">{label}</span>
      <span className={cn('font-mono text-slate-300', small && 'text-[10px]')}>{value}</span>
    </div>
  )
}
