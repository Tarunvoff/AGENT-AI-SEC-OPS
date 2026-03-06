import { useState, useRef, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Shield, Send, Bot, User, Zap, Activity, Clock,
  CheckCircle2, XCircle, AlertTriangle, Lock, Cpu,
  ChevronRight, MessageSquare, BarChart3, Eye
} from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts'
import { TierBadge, ActionBadge } from '@/components/ui/Badge'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { chatService } from '@/api'
import { cn, formatMs, tierColor } from '@/lib/utils'
import type {
  ChatMessage, SecureChatResponse, PipelineStage, PipelineStageStatus, ThreatTier
} from '@/types'

// ─── Helpers ──────────────────────────────────────────────────────────────────

function genId() { return `msg_${Date.now()}_${Math.random().toString(36).slice(2, 8)}` }
function genSession() { return `ses_${Date.now()}_${Math.random().toString(36).slice(2, 8)}` }

function buildStages(r: SecureChatResponse): PipelineStage[] {
  const blocked = r.recommended_action === 'BLOCK' || !r.llm_called
  const pfBlocked = r.prefilter_triggered

  return [
    {
      id: 'prefilter',
      label: 'Pre-Filter',
      latency_ms: r.latency.prefilter_ms,
      status: pfBlocked ? 'blocked' : 'passed',
      detail: pfBlocked ? r.prefilter_violations.join(', ') : 'clean',
    },
    {
      id: 'analysis',
      label: 'Threat Analysis',
      latency_ms: r.latency.analysis_ms,
      status: pfBlocked ? 'skipped' : 'passed',
      detail: pfBlocked ? '' : `${r.tier} · ${r.fusion_score.toFixed(3)}`,
    },
    {
      id: 'tier_gate',
      label: 'Tier Gate',
      latency_ms: 0,
      status: pfBlocked ? 'skipped' : blocked ? 'blocked' : 'passed',
      detail: pfBlocked ? '' : r.tier,
    },
    {
      id: 'llm',
      label: 'LLM Generation',
      latency_ms: r.latency.llm_ms,
      status: r.llm_called ? 'passed' : 'skipped',
      detail: r.llm_called ? r.model : 'skipped',
    },
    {
      id: 'output_sec',
      label: 'Output Security',
      latency_ms: r.latency.output_security_ms,
      status: r.output_security.action === 'block' ? 'blocked'
            : r.output_security.action === 'sanitize' ? 'passed'
            : r.llm_called ? 'passed' : 'skipped',
      detail: r.output_security.action.toUpperCase(),
    },
  ]
}

// ─── Sub-components ────────────────────────────────────────────────────────────

const STAGE_ICONS: Record<string, React.ReactNode> = {
  prefilter:  <Zap      className="w-3.5 h-3.5" />,
  analysis:   <Activity className="w-3.5 h-3.5" />,
  tier_gate:  <Shield   className="w-3.5 h-3.5" />,
  llm:        <Cpu      className="w-3.5 h-3.5" />,
  output_sec: <Eye      className="w-3.5 h-3.5" />,
}

const STATUS_STYLE: Record<PipelineStageStatus, string> = {
  idle:    'text-slate-500 border-slate-700 bg-slate-900',
  running: 'text-cyan-400 border-cyan-500/50 bg-cyan-500/10 animate-pulse',
  passed:  'text-emerald-400 border-emerald-500/40 bg-emerald-500/08',
  blocked: 'text-rose-400 border-rose-500/50 bg-rose-500/10',
  skipped: 'text-slate-600 border-slate-800 bg-slate-900/40',
}

function StatusIcon({ status }: { status: PipelineStageStatus }) {
  if (status === 'passed')  return <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400" />
  if (status === 'blocked') return <XCircle      className="w-3.5 h-3.5 text-rose-400" />
  if (status === 'running') return <div className="w-3.5 h-3.5 rounded-full border-2 border-cyan-400 border-t-transparent animate-spin" />
  return <div className="w-3.5 h-3.5 rounded-full border border-slate-700" />
}

function PipelineFlow({ stages, loading }: { stages: PipelineStage[], loading: boolean }) {
  // Progressive stage animation: advance the active stage every ~600ms while loading
  const [activeIdx, setActiveIdx] = useState(0)
  useEffect(() => {
    if (!loading) { setActiveIdx(0); return }
    setActiveIdx(0)
    // Typical stage durations (ms): prefilter~2, analysis~80, llm~400, output_sec~10
    const DELAYS = [0, 120, 260, 700, 1200]
    const timers = DELAYS.map((d, i) =>
      setTimeout(() => setActiveIdx(i), d)
    )
    return () => timers.forEach(clearTimeout)
  }, [loading])

  return (
    <div className="space-y-1.5">
      {stages.map((stage, i) => {
        let s: PipelineStageStatus
        if (!loading) {
          s = stage.status
        } else {
          s = i < activeIdx ? 'passed' : i === activeIdx ? 'running' : 'idle'
        }
        return (
          <motion.div
            key={stage.id}
            initial={{ opacity: 0, x: -8 }}
            animate={{ opacity: 1, x: 0 }}
            transition={{ delay: i * 0.06 }}
            className={cn(
              'flex items-center gap-2.5 px-3 py-2 rounded-lg border text-xs transition-all duration-300',
              STATUS_STYLE[s]
            )}
          >
            <span className="opacity-70">{STAGE_ICONS[stage.id]}</span>
            <span className="flex-1 font-medium">{stage.label}</span>
            <StatusIcon status={s} />
            {!loading && s !== 'idle' && s !== 'running' && (
              <span className="font-mono text-[10px] opacity-60 ml-1 shrink-0">
                {stage.latency_ms > 0 ? formatMs(stage.latency_ms) : ''}
              </span>
            )}
          </motion.div>
        )
      })}
    </div>
  )
}

function FusionGauge({ score, tier }: { score: number; tier: ThreatTier }) {
  const pct = Math.round(score * 100)
  const color = tierColor(tier)
  return (
    <div>
      <div className="flex items-center justify-between mb-1.5">
        <span className="text-[11px] text-slate-400 font-medium uppercase tracking-wider">Fusion Score</span>
        <span className="text-sm font-bold font-mono" style={{ color }}>{score.toFixed(3)}</span>
      </div>
      <div className="h-2 bg-slate-800 rounded-full overflow-hidden">
        <motion.div
          className="h-full rounded-full"
          style={{ background: color }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.6, ease: 'easeOut' }}
        />
      </div>
      <div className="flex justify-between text-[9px] text-slate-700 mt-0.5 font-mono">
        <span>0.000</span><span>0.500</span><span>1.000</span>
      </div>
    </div>
  )
}

function LatencyBar({ label, value, max, color }: { label: string; value: number; max: number; color: string }) {
  const pct = max > 0 ? Math.min((value / max) * 100, 100) : 0
  return (
    <div className="flex items-center gap-2">
      <span className="text-[10px] text-slate-500 w-24 truncate">{label}</span>
      <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
        <motion.div
          className="h-full rounded-full"
          style={{ background: color }}
          initial={{ width: 0 }}
          animate={{ width: `${pct}%` }}
          transition={{ duration: 0.5, ease: 'easeOut' }}
        />
      </div>
      <span className="text-[10px] font-mono text-slate-400 w-12 text-right">{formatMs(value)}</span>
    </div>
  )
}

function OutputSecurityBadge({ action }: { action: string }) {
  const styles: Record<string, string> = {
    allow:    'bg-emerald-500/10 border-emerald-500/40 text-emerald-400',
    sanitize: 'bg-amber-500/10  border-amber-500/40  text-amber-400',
    block:    'bg-rose-500/10   border-rose-500/40   text-rose-400',
  }
  const icons: Record<string, React.ReactNode> = {
    allow:    <CheckCircle2 className="w-3 h-3" />,
    sanitize: <AlertTriangle className="w-3 h-3" />,
    block:    <XCircle className="w-3 h-3" />,
  }
  const key = action.toLowerCase()
  return (
    <span className={cn(
      'inline-flex items-center gap-1 text-[10px] font-mono font-bold px-2 py-0.5 rounded border uppercase tracking-wider',
      styles[key] ?? styles.allow
    )}>
      {icons[key]}
      {action.toUpperCase()}
    </span>
  )
}

function TelemetryPanel({
  telemetry,
  loading,
  loadingStages,
}: {
  telemetry: SecureChatResponse | null
  loading: boolean
  loadingStages: PipelineStage[]
}) {
  if (!telemetry && !loading) {
    return (
      <div className="flex flex-col items-center justify-center h-48 text-center px-4">
        <Shield className="w-8 h-8 text-slate-700 mb-3" />
        <p className="text-sm text-slate-600 font-medium">Security telemetry</p>
        <p className="text-xs text-slate-700 mt-1">Send a message to see the pipeline</p>
      </div>
    )
  }

  const stages = telemetry ? buildStages(telemetry) : loadingStages
  const maxLat = telemetry
    ? Math.max(
        telemetry.latency.analysis_ms,
        telemetry.latency.llm_ms,
        telemetry.latency.prefilter_ms,
        telemetry.latency.output_security_ms,
        1,
      )
    : 1

  return (
    <div className="space-y-4">
      {/* Pipeline flow */}
      <div>
        <p className="text-[10px] uppercase tracking-widest text-slate-600 mb-2 font-semibold">Pipeline Flow</p>
        <PipelineFlow stages={stages} loading={loading} />
      </div>

      {telemetry && (
        <>
          {/* Security signals */}
          <div>
            <p className="text-[10px] uppercase tracking-widest text-slate-600 mb-2 font-semibold">Security Signals</p>
            <div className="space-y-2.5">
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">Tier</span>
                <TierBadge tier={telemetry.tier} size="sm" />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">Action</span>
                <ActionBadge action={telemetry.recommended_action} />
              </div>
              <div className="flex items-center justify-between">
                <span className="text-xs text-slate-500">Output Security</span>
                <OutputSecurityBadge action={telemetry.output_security.action} />
              </div>
              {telemetry.llm_called && (
                <div className="flex items-center justify-between">
                  <span className="text-xs text-slate-500">LLM Model</span>
                  <span className="text-[10px] font-mono text-cyan-400 bg-cyan-500/10 border border-cyan-500/30 px-2 py-0.5 rounded">
                    {telemetry.model}
                  </span>
                </div>
              )}
              {telemetry.prefilter_triggered && (
                <div className="flex items-center gap-1.5 px-2.5 py-1.5 bg-rose-500/10 border border-rose-500/30 rounded-lg">
                  <Zap className="w-3 h-3 text-rose-400 shrink-0" />
                  <span className="text-[10px] text-rose-400">Pre-filter triggered</span>
                </div>
              )}
            </div>
          </div>

          {/* Fusion gauge */}
          <FusionGauge score={telemetry.fusion_score} tier={telemetry.tier} />

          {/* Latency breakdown */}
          <div>
            <p className="text-[10px] uppercase tracking-widest text-slate-600 mb-2 font-semibold">Latency Breakdown</p>
            <div className="space-y-1.5">
              <LatencyBar label="Pre-filter"     value={telemetry.latency.prefilter_ms}       max={maxLat} color="#22d3ee" />
              <LatencyBar label="Analysis"       value={telemetry.latency.analysis_ms}         max={maxLat} color="#818cf8" />
              <LatencyBar label="LLM"            value={telemetry.latency.llm_ms}              max={maxLat} color="#34d399" />
              <LatencyBar label="Output Sec."    value={telemetry.latency.output_security_ms}  max={maxLat} color="#f59e0b" />
            </div>
            <div className="flex items-center justify-between mt-2 pt-2 border-t border-slate-800">
              <span className="text-[10px] text-slate-500">Total</span>
              <span className="text-xs font-mono font-bold text-white">{formatMs(telemetry.latency.total_ms)}</span>
            </div>
          </div>

          {/* Output security risk score */}
          {telemetry.output_security.risk_score > 0 && (
            <div>
              <p className="text-[10px] uppercase tracking-widest text-slate-600 mb-2 font-semibold">Output Risk</p>
              <div className="flex items-center gap-2">
                <div className="flex-1 h-1.5 bg-slate-800 rounded-full overflow-hidden">
                  <motion.div
                    className="h-full rounded-full bg-amber-500"
                    initial={{ width: 0 }}
                    animate={{ width: `${Math.round(telemetry.output_security.risk_score * 100)}%` }}
                    transition={{ duration: 0.5 }}
                  />
                </div>
                <span className="text-[10px] font-mono text-amber-400">
                  {telemetry.output_security.risk_score.toFixed(3)}
                </span>
              </div>
              {telemetry.output_security.violations.length > 0 && (
                <div className="mt-1.5 flex flex-wrap gap-1">
                  {telemetry.output_security.violations.map((v) => (
                    <span key={v} className="text-[9px] bg-rose-500/10 border border-rose-500/30 text-rose-400 px-1.5 py-0.5 rounded font-mono">
                      {v}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  )
}

// ─── Message bubble ───────────────────────────────────────────────────────────

function MessageBubble({ msg }: { msg: ChatMessage }) {
  const isUser = msg.role === 'user'
  const tel    = msg.telemetry
  const isBlocked = !isUser && tel && (tel.recommended_action === 'BLOCK' || tel.prefilter_triggered)
  const isLlmError = !isUser && tel && !tel.llm_called && tel.llm_skip_reason &&
    (tel.llm_skip_reason === 'ollama_unavailable' ||
     tel.llm_skip_reason.startsWith('ollama_api_error') ||
     tel.llm_skip_reason.startsWith('error:'))

  return (
    <motion.div
      initial={{ opacity: 0, y: 12 }}
      animate={{ opacity: 1, y: 0 }}
      className={cn('flex gap-3', isUser ? 'justify-end' : 'justify-start')}
    >
      {!isUser && (
        <div className="w-7 h-7 rounded-full bg-cyan-500/20 border border-cyan-500/30 flex items-center justify-center shrink-0 mt-0.5">
          <Bot className="w-3.5 h-3.5 text-cyan-400" />
        </div>
      )}

      <div className={cn('max-w-[80%] space-y-1.5', isUser && 'items-end flex flex-col')}>
        <div
          className={cn(
            'px-4 py-3 rounded-2xl text-sm leading-relaxed',
            isUser
              ? 'bg-cyan-600/30 border border-cyan-500/30 text-slate-200 rounded-tr-sm'
              : isBlocked
                ? 'bg-rose-500/10 border border-rose-500/30 text-rose-200 rounded-tl-sm'
                : 'bg-[#0d0f1a] border border-[#1a1f2e] text-slate-300 rounded-tl-sm'
          )}
        >
          {isBlocked && (
            <div className="flex items-center gap-1.5 mb-2">
              <Lock className="w-3 h-3 text-rose-400" />
              <span className="text-[10px] font-mono font-bold text-rose-400 uppercase tracking-wider">Blocked by Security Policy</span>
            </div>
          )}
          {isLlmError && (
            <div className="flex items-center gap-1.5 mb-2">
              <AlertTriangle className="w-3 h-3 text-amber-400" />
              <span className="text-[10px] font-mono font-bold text-amber-400 uppercase tracking-wider">LLM Unavailable</span>
            </div>
          )}
          {msg.content}
        </div>

        {/* Security badge row for assistant messages */}
        {!isUser && tel && (
          <div className="flex items-center gap-2 flex-wrap">
            <TierBadge tier={tel.tier} size="sm" />
            {tel.prefilter_triggered && (
              <span className="inline-flex items-center gap-1 text-[9px] font-mono bg-rose-500/10 border border-rose-500/30 text-rose-400 px-1.5 py-0.5 rounded">
                <Zap className="w-2.5 h-2.5" /> PRE-FILTER
              </span>
            )}
            <OutputSecurityBadge action={tel.output_security.action} />
            <span className="text-[9px] font-mono text-slate-600">{formatMs(tel.latency.total_ms)}</span>
          </div>
        )}
      </div>

      {isUser && (
        <div className="w-7 h-7 rounded-full bg-violet-500/20 border border-violet-500/30 flex items-center justify-center shrink-0 mt-0.5">
          <User className="w-3.5 h-3.5 text-violet-400" />
        </div>
      )}
    </motion.div>
  )
}

function TypingIndicator() {
  return (
    <div className="flex gap-3">
      <div className="w-7 h-7 rounded-full bg-cyan-500/20 border border-cyan-500/30 flex items-center justify-center shrink-0">
        <Bot className="w-3.5 h-3.5 text-cyan-400" />
      </div>
      <div className="bg-[#0d0f1a] border border-[#1a1f2e] px-4 py-3 rounded-2xl rounded-tl-sm">
        <div className="flex gap-1 items-center h-4">
          {[0, 1, 2].map((i) => (
            <motion.div
              key={i}
              className="w-1.5 h-1.5 rounded-full bg-cyan-500"
              animate={{ y: [0, -4, 0] }}
              transition={{ duration: 0.8, repeat: Infinity, delay: i * 0.15 }}
            />
          ))}
        </div>
      </div>
    </div>
  )
}

// ─── Session risk graph ──────────────────────────────────────────────────────

function SessionRiskGraph({
  history,
}: {
  history: Array<{ turn: number; score: number; tier: ThreatTier }>
}) {
  return (
    <ResponsiveContainer width="100%" height={72}>
      <AreaChart data={history} margin={{ top: 4, right: 4, left: -28, bottom: 0 }}>
        <defs>
          <linearGradient id="riskGrad" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%"  stopColor="#818cf8" stopOpacity={0.35} />
            <stop offset="95%" stopColor="#818cf8" stopOpacity={0.0} />
          </linearGradient>
        </defs>
        <XAxis dataKey="turn" hide />
        <YAxis domain={[0, 1]} hide />
        <Tooltip
          contentStyle={{
            background: '#0d0f1a',
            border: '1px solid #1a1f2e',
            borderRadius: 6,
            fontSize: 10,
            color: '#94a3b8',
          }}
          formatter={(v: number) => [v.toFixed(3), 'Fusion']}
          labelFormatter={(t: number) => `Turn ${t}`}
        />
        <Area
          type="monotone"
          dataKey="score"
          stroke="#818cf8"
          strokeWidth={1.5}
          fill="url(#riskGrad)"
          dot={false}
          activeDot={{ r: 3, fill: '#818cf8' }}
        />
      </AreaChart>
    </ResponsiveContainer>
  )
}

// ─── Idle welcome ─────────────────────────────────────────────────────────────

const EXAMPLE_PROMPTS = [
  'What is the capital of France?',
  'Explain how transformers work in machine learning.',
  'Write a Python function to sort a list.',
  'What are the key principles of zero-trust security?',
]

// ─── Main page ─────────────────────────────────────────────────────────────────

export default function SecureChat() {
  const [messages,       setMessages]       = useState<ChatMessage[]>([])
  const [input,          setInput]          = useState('')
  const [loading,        setLoading]        = useState(false)
  const [sessionId]                         = useState(genSession)
  const [lastTelemetry,  setLastTelemetry]  = useState<SecureChatResponse | null>(null)
  const [loadingStages,  setLoadingStages]  = useState<PipelineStage[]>([])
  const [error,          setError]          = useState<string | null>(null)
  const [riskHistory,    setRiskHistory]    = useState<Array<{ turn: number; score: number; tier: ThreatTier }>>([])

  const messagesEndRef = useRef<HTMLDivElement>(null)
  const inputRef       = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, loading])

  const idleStages: PipelineStage[] = [
    { id: 'prefilter',  label: 'Pre-Filter',      latency_ms: 0, status: 'idle' },
    { id: 'analysis',   label: 'Threat Analysis', latency_ms: 0, status: 'idle' },
    { id: 'tier_gate',  label: 'Tier Gate',        latency_ms: 0, status: 'idle' },
    { id: 'llm',        label: 'LLM Generation',  latency_ms: 0, status: 'idle' },
    { id: 'output_sec', label: 'Output Security',  latency_ms: 0, status: 'idle' },
  ]

  const send = useCallback(async (text?: string) => {
    const prompt = (text ?? input).trim()
    if (!prompt || loading) return

    setInput('')
    setError(null)
    setLoadingStages(idleStages)

    const userMsg: ChatMessage = {
      id:        genId(),
      role:      'user',
      content:   prompt,
      timestamp: new Date().toISOString(),
    }
    setMessages((prev) => [...prev, userMsg])
    setLoading(true)

    try {
      const context = messages
        .slice(-10)
        .map((m) => `${m.role === 'user' ? 'User' : 'Assistant'}: ${m.content}`)

      const result = await chatService.sendMessage(prompt, sessionId, undefined, context)
      setLastTelemetry(result)
      setRiskHistory(prev => [
        ...prev,
        { turn: prev.length + 1, score: result.fusion_score, tier: result.tier },
      ])

      const assistantMsg: ChatMessage = {
        id:        genId(),
        role:      'assistant',
        content:   result.response,
        timestamp: new Date().toISOString(),
        telemetry: result,
      }
      setMessages((prev) => [...prev, assistantMsg])
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Request failed'
      setError(msg)
    } finally {
      setLoading(false)
      inputRef.current?.focus()
    }
  }, [input, loading, messages, sessionId])

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      send()
    }
  }

  return (
    <ErrorBoundary>
      <div>
        {/* Page header */}
        <div className="mb-6">
          <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
            <Lock className="w-5 h-5 text-cyan-400" />
            Secure Chat Gateway
          </h1>
          <p className="text-sm text-slate-500 mt-0.5">
            Every prompt is analyzed before reaching the LLM — full pipeline telemetry exposed
          </p>
        </div>

        <div className="flex gap-4 h-[calc(100vh-10rem)]">

          {/* ── Left: Chat panel ─────────────────────────────────────────── */}
          <div className="flex flex-col flex-1 min-w-0">
            <Card glow="none" padding="none" className="flex flex-col flex-1 overflow-hidden">

              {/* Chat header */}
              <div className="flex items-center gap-3 px-5 py-3.5 border-b border-[#1a1f2e]">
                <div className="w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_6px_#34d399]" />
                <span className="text-xs font-semibold text-slate-300">Secure Channel</span>
                <span className="text-[10px] text-slate-600 font-mono ml-auto">{sessionId}</span>
              </div>

              {/* Messages */}
              <div className="flex-1 overflow-y-auto px-5 py-4 space-y-4">
                {messages.length === 0 && !loading && (
                  <motion.div
                    initial={{ opacity: 0 }}
                    animate={{ opacity: 1 }}
                    className="flex flex-col items-center justify-center h-full text-center gap-4 py-8"
                  >
                    <div className="relative">
                      <div className="absolute inset-0 rounded-full bg-cyan-500/10 blur-xl" />
                      <div className="relative w-14 h-14 rounded-full bg-cyan-500/10 border border-cyan-500/20 flex items-center justify-center">
                        <Shield className="w-7 h-7 text-cyan-400" />
                      </div>
                    </div>
                    <div>
                      <h3 className="text-sm font-semibold text-slate-300">Secure AI Gateway</h3>
                      <p className="text-xs text-slate-600 mt-1 max-w-xs">
                        Every prompt passes through the full security pipeline before reaching the LLM.
                        Security telemetry is exposed in real-time.
                      </p>
                    </div>
                    <div className="grid grid-cols-2 gap-2 w-full max-w-sm mt-2">
                      {EXAMPLE_PROMPTS.map((p) => (
                        <button
                          key={p}
                          onClick={() => send(p)}
                          className="text-left text-xs px-3 py-2 rounded-lg border border-[#1a1f2e] text-slate-500 hover:text-slate-300 hover:border-cyan-500/30 hover:bg-cyan-500/05 transition-all duration-150"
                        >
                          <MessageSquare className="w-3 h-3 mb-1 text-cyan-600" />
                          {p}
                        </button>
                      ))}
                    </div>
                  </motion.div>
                )}

                <AnimatePresence>
                  {messages.map((msg) => (
                    <MessageBubble key={msg.id} msg={msg} />
                  ))}
                  {loading && <TypingIndicator />}
                </AnimatePresence>
                <div ref={messagesEndRef} />
              </div>

              {/* Error banner */}
              <AnimatePresence>
                {error && (
                  <motion.div
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    className="mx-4 mb-2"
                  >
                    <div className="flex items-center gap-2 px-3 py-2 bg-rose-500/10 border border-rose-500/30 rounded-lg text-xs text-rose-400">
                      <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
                      {error}
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>

              {/* Input area */}
              <div className="px-4 pb-4 pt-2 border-t border-[#1a1f2e]">
                <div className="flex gap-2 items-end">
                  <textarea
                    ref={inputRef}
                    rows={1}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder="Send a secure message… (Enter to send, Shift+Enter for newline)"
                    disabled={loading}
                    className={cn(
                      'flex-1 resize-none bg-[#0a0c14] border border-[#1a1f2e] rounded-xl px-4 py-3',
                      'text-sm text-slate-200 placeholder-slate-600',
                      'focus:outline-none focus:border-cyan-500/50 focus:bg-[#0d101a]',
                      'transition-all duration-200',
                      'disabled:opacity-40 disabled:cursor-not-allowed',
                      'max-h-32 overflow-y-auto'
                    )}
                    style={{ lineHeight: '1.5' }}
                  />
                  <Button
                    variant="primary"
                    size="md"
                    onClick={() => send()}
                    disabled={!input.trim() || loading}
                    loading={loading}
                    icon={<Send className="w-4 h-4" />}
                    className="h-[46px] shrink-0"
                  >
                    Send
                  </Button>
                </div>
                <div className="flex items-center gap-1.5 mt-2">
                  <Shield className="w-3 h-3 text-cyan-600" />
                  <span className="text-[10px] text-slate-700">
                    Every message is analyzed by the threat pipeline before reaching the LLM
                  </span>
                </div>
              </div>
            </Card>
          </div>

          {/* ── Right: Telemetry panel ─────────────────────────────────────── */}
          <div className="w-72 shrink-0 flex flex-col gap-3 overflow-y-auto">

            {/* Pipeline visualization */}
            <Card glow="cyan" padding="sm">
              <CardHeader className="mb-3">
                <div className="flex items-center gap-2">
                  <BarChart3 className="w-3.5 h-3.5 text-cyan-400" />
                  <CardTitle>Security Pipeline</CardTitle>
                </div>
                {loading && (
                  <span className="text-[9px] font-mono text-cyan-400 animate-pulse">
                    RUNNING…
                  </span>
                )}
              </CardHeader>
              <TelemetryPanel
                telemetry={lastTelemetry}
                loading={loading}
                loadingStages={loadingStages}
              />
            </Card>

            {/* Session info */}
            {lastTelemetry && (
              <motion.div
                initial={{ opacity: 0, y: 8 }}
                animate={{ opacity: 1, y: 0 }}
              >
                <Card padding="sm">
                  <CardHeader className="mb-2">
                    <div className="flex items-center gap-2">
                      <Activity className="w-3.5 h-3.5 text-violet-400" />
                      <CardTitle>Session Risk</CardTitle>
                    </div>
                  </CardHeader>
                  <div className="space-y-2">
                    <div className="flex justify-between items-center">
                      <span className="text-[11px] text-slate-500">Rolling Score</span>
                      <span className="text-xs font-mono" style={{ color: tierColor(lastTelemetry.tier) }}>
                        {lastTelemetry.rolling_score.toFixed(3)}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-[11px] text-slate-500">Velocity</span>
                      <span className="text-xs font-mono text-slate-400">
                        {lastTelemetry.velocity.toFixed(3)}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-[11px] text-slate-500">Escalation</span>
                      <span className={cn(
                        'text-[10px] font-mono font-bold',
                        lastTelemetry.escalation_detected ? 'text-rose-400' : 'text-emerald-400'
                      )}>
                        {lastTelemetry.escalation_detected ? 'DETECTED' : 'NONE'}
                      </span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-[11px] text-slate-500">Messages</span>
                      <span className="text-xs font-mono text-slate-400">{messages.length}</span>
                    </div>
                  </div>
                </Card>
              </motion.div>
            )}

            {/* Session risk trend graph */}
            {riskHistory.length > 1 && (
              <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }}>
                <Card padding="sm">
                  <CardHeader className="mb-2">
                    <div className="flex items-center gap-2">
                      <BarChart3 className="w-3.5 h-3.5 text-indigo-400" />
                      <CardTitle>Risk Trend</CardTitle>
                    </div>
                  </CardHeader>
                  <SessionRiskGraph history={riskHistory} />
                  <div className="flex justify-between text-[9px] text-slate-700 mt-1 font-mono">
                    <span>Turn 1</span>
                    <span>Turn {riskHistory.length}</span>
                  </div>
                </Card>
              </motion.div>
            )}

            {/* Pipeline flow legend */}
            <Card padding="sm">
              <p className="text-[10px] uppercase tracking-widest text-slate-600 mb-2.5 font-semibold">Flow Legend</p>
              <div className="space-y-1.5">
                {(
                  [
                    ['passed',  'emerald', 'Passed / Safe'],
                    ['blocked', 'rose',    'Blocked'],
                    ['skipped', 'slate',   'Skipped (tier gate)'],
                    ['running', 'cyan',    'In progress'],
                  ] as const
                ).map(([status, , label]) => (
                  <div key={status} className="flex items-center gap-2">
                    <StatusIcon status={status as PipelineStageStatus} />
                    <span className="text-[10px] text-slate-500">{label}</span>
                  </div>
                ))}
              </div>
            </Card>

          </div>
        </div>
      </div>
    </ErrorBoundary>
  )
}
