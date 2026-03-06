import { useState, useEffect, useRef, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import {
  Brain, Search, PenLine, CheckCheck, Sparkles,
  Send, Loader2, CheckCircle2, XCircle, Clock,
  ChevronDown, ChevronUp, AlertTriangle, RotateCcw,
} from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { Button } from '@/components/ui/Button'
import { taskService } from '@/api'
import { cn } from '@/lib/utils'
import type { AgentTask, TaskStatus } from '@/types'

// ─── Constants ─────────────────────────────────────────────────────────────────

const POLL_INTERVAL_MS = 2500

const PIPELINE_STAGES: { key: TaskStatus | 'done'; label: string; icon: React.ReactNode }[] = [
  { key: 'planning',    label: 'Planner',    icon: <Brain      className="w-4 h-4" /> },
  { key: 'researching', label: 'Researcher', icon: <Search     className="w-4 h-4" /> },
  { key: 'writing',     label: 'Writer',     icon: <PenLine    className="w-4 h-4" /> },
  { key: 'reviewing',   label: 'Reviewer',   icon: <CheckCheck className="w-4 h-4" /> },
  { key: 'done',        label: 'Done',       icon: <Sparkles   className="w-4 h-4" /> },
]

const STATUS_ORDER: TaskStatus[] = ['planning', 'researching', 'writing', 'reviewing', 'done', 'failed']

function stageIndex(status: TaskStatus): number {
  const map: Record<TaskStatus, number> = {
    planning: 0, researching: 1, writing: 2, reviewing: 3, done: 4, failed: -1,
  }
  return map[status] ?? -1
}

// ─── Sub-components ────────────────────────────────────────────────────────────

function PipelineProgress({ status }: { status: TaskStatus }) {
  const currentIdx = stageIndex(status)
  const failed     = status === 'failed'

  return (
    <div className="flex items-center gap-1 w-full overflow-x-auto py-2">
      {PIPELINE_STAGES.map((stage, i) => {
        const completed = !failed && currentIdx > i
        const active    = !failed && currentIdx === i
        const isFailed  = failed && i === Math.max(currentIdx, 0)

        return (
          <div key={stage.key} className="flex items-center gap-1 flex-shrink-0">
            <motion.div
              animate={active ? { scale: [1, 1.08, 1] } : {}}
              transition={{ repeat: Infinity, duration: 1.4 }}
              className={cn(
                'flex items-center gap-1.5 px-3 py-1.5 rounded-full text-xs font-medium border transition-all duration-300',
                completed
                  ? 'bg-emerald-500/15 border-emerald-500/40 text-emerald-400'
                  : active
                  ? 'bg-cyan-500/15 border-cyan-500/50 text-cyan-300'
                  : isFailed
                  ? 'bg-rose-500/15 border-rose-500/40 text-rose-400'
                  : 'bg-slate-900 border-slate-700 text-slate-600'
              )}
            >
              {completed ? <CheckCircle2 className="w-3.5 h-3.5" /> :
               active    ? <Loader2      className="w-3.5 h-3.5 animate-spin" /> :
               isFailed  ? <XCircle      className="w-3.5 h-3.5" /> :
               stage.icon}
              <span>{stage.label}</span>
            </motion.div>
            {i < PIPELINE_STAGES.length - 1 && (
              <div className={cn(
                'w-5 h-px flex-shrink-0 transition-colors duration-500',
                completed ? 'bg-emerald-500/50' : 'bg-slate-700',
              )} />
            )}
          </div>
        )
      })}
    </div>
  )
}

function OutputPanel({
  title,
  content,
  accent = 'slate',
  defaultOpen = false,
}: {
  title: string
  content: string
  accent?: 'cyan' | 'violet' | 'amber' | 'emerald' | 'rose' | 'slate'
  defaultOpen?: boolean
}) {
  const [open, setOpen] = useState(defaultOpen)

  const accentClass: Record<string, string> = {
    cyan:    'text-cyan-400 border-cyan-500/30',
    violet:  'text-violet-400 border-violet-500/30',
    amber:   'text-amber-400 border-amber-500/30',
    emerald: 'text-emerald-400 border-emerald-500/30',
    rose:    'text-rose-400 border-rose-500/30',
    slate:   'text-slate-400 border-slate-700',
  }

  return (
    <div className={cn('border rounded-lg overflow-hidden', accentClass[accent])}>
      <button
        onClick={() => setOpen(v => !v)}
        className="w-full flex items-center justify-between px-4 py-2.5 text-sm font-medium hover:bg-white/[0.03] transition-colors"
      >
        <span className={accentClass[accent].split(' ')[0]}>{title}</span>
        {open ? <ChevronUp className="w-4 h-4 text-slate-500" /> : <ChevronDown className="w-4 h-4 text-slate-500" />}
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.div
            key="body"
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden"
          >
            <div className="px-4 pb-4 pt-1">
              <pre className="text-xs text-slate-300 whitespace-pre-wrap font-mono leading-relaxed max-h-80 overflow-y-auto">
                {content}
              </pre>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

function RevisionBadge({ count }: { count: number }) {
  if (count === 0) return null
  return (
    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded text-[10px] font-medium bg-amber-500/15 text-amber-400 border border-amber-500/30">
      <RotateCcw className="w-3 h-3" />
      {count} revision{count > 1 ? 's' : ''}
    </span>
  )
}

// ─── Main Page ─────────────────────────────────────────────────────────────────

export default function TaskRunner() {
  const [inputText, setInputText]   = useState('')
  const [task, setTask]             = useState<AgentTask | null>(null)
  const [submitting, setSubmitting] = useState(false)
  const [error, setError]           = useState<string | null>(null)
  const pollerRef                   = useRef<ReturnType<typeof setInterval> | null>(null)

  const stopPolling = useCallback(() => {
    if (pollerRef.current) {
      clearInterval(pollerRef.current)
      pollerRef.current = null
    }
  }, [])

  const startPolling = useCallback((taskId: string) => {
    stopPolling()
    pollerRef.current = setInterval(async () => {
      try {
        const updated = await taskService.getTask(taskId)
        setTask(updated)
        if (updated.status === 'done' || updated.status === 'failed') {
          stopPolling()
        }
      } catch {
        // keep polling; transient error
      }
    }, POLL_INTERVAL_MS)
  }, [stopPolling])

  useEffect(() => () => stopPolling(), [stopPolling])

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault()
    const trimmed = inputText.trim()
    if (!trimmed) return

    setSubmitting(true)
    setError(null)
    setTask(null)
    stopPolling()

    try {
      const newTask = await taskService.createTask(trimmed)
      setTask(newTask)
      startPolling(newTask.id)
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to create task. Is the backend running?'
      setError(msg)
    } finally {
      setSubmitting(false)
    }
  }

  function handleReset() {
    stopPolling()
    setTask(null)
    setError(null)
    setInputText('')
  }

  const isRunning = task && task.status !== 'done' && task.status !== 'failed'

  return (
    <div className="p-6 max-w-4xl mx-auto space-y-6">
      {/* Header */}
      <div>
        <h1 className="text-2xl font-bold text-white tracking-tight">Agent Pipeline</h1>
        <p className="text-sm text-slate-400 mt-1">
          Submit a topic or question — the multi-agent pipeline will plan, research, write, and review a report.
        </p>
      </div>

      {/* Input form */}
      <Card>
        <CardHeader>
          <CardTitle className="text-base">New Task</CardTitle>
        </CardHeader>
        <form onSubmit={handleSubmit} className="px-5 pb-5 space-y-3">
          <textarea
            value={inputText}
            onChange={e => setInputText(e.target.value)}
            placeholder="Enter your topic or research question…"
            disabled={submitting || !!isRunning}
            rows={4}
            className={cn(
              'w-full bg-[#0d1117] border border-[#1a1f2e] rounded-lg px-3 py-2.5 text-sm text-slate-200',
              'placeholder:text-slate-600 resize-none focus:outline-none focus:border-cyan-500/50',
              'transition-colors disabled:opacity-50 disabled:cursor-not-allowed',
            )}
          />
          <div className="flex gap-2">
            <Button
              type="submit"
              disabled={submitting || !!isRunning || !inputText.trim()}
              className="flex items-center gap-2"
            >
              {submitting
                ? <Loader2 className="w-4 h-4 animate-spin" />
                : <Send className="w-4 h-4" />
              }
              {submitting ? 'Starting…' : 'Run Pipeline'}
            </Button>
            {(task || error) && (
              <Button type="button" variant="ghost" onClick={handleReset}>
                Reset
              </Button>
            )}
          </div>
        </form>
      </Card>

      {/* Error state */}
      {error && (
        <div className="flex items-start gap-3 px-4 py-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-400 text-sm">
          <AlertTriangle className="w-4 h-4 mt-0.5 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Task status card */}
      <AnimatePresence>
        {task && (
          <motion.div
            key={task.id}
            initial={{ opacity: 0, y: 12 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            className="space-y-4"
          >
            {/* Pipeline progress */}
            <Card>
              <CardHeader>
                <div className="flex items-center justify-between">
                  <CardTitle className="text-base">Pipeline Progress</CardTitle>
                  <div className="flex items-center gap-2">
                    <RevisionBadge count={task.revision_count} />
                    <span className={cn(
                      'text-xs px-2 py-0.5 rounded-full border font-medium',
                      task.status === 'done'   ? 'bg-emerald-500/15 border-emerald-500/30 text-emerald-400' :
                      task.status === 'failed' ? 'bg-rose-500/15 border-rose-500/30 text-rose-400' :
                      'bg-cyan-500/15 border-cyan-500/30 text-cyan-400',
                    )}>
                      {task.status}
                    </span>
                  </div>
                </div>
              </CardHeader>
              <div className="px-5 pb-5">
                <PipelineProgress status={task.status} />
              </div>
            </Card>

            {/* Intermediate outputs */}
            <div className="space-y-2">
              {task.plan && (
                <OutputPanel title="📋 Plan" content={task.plan} accent="cyan" />
              )}
              {task.research && (
                <OutputPanel title="🔍 Research Notes" content={task.research} accent="violet" />
              )}
              {task.draft && (
                <OutputPanel
                  title={task.status === 'done' ? '✅ Final Report' : '✍️ Draft'}
                  content={task.draft}
                  accent={task.status === 'done' ? 'emerald' : 'amber'}
                  defaultOpen={task.status === 'done'}
                />
              )}
              {task.review_feedback && (
                <OutputPanel
                  title="📝 Reviewer Feedback"
                  content={task.review_feedback}
                  accent="rose"
                  defaultOpen
                />
              )}
            </div>

            {/* Final report hero */}
            {task.status === 'done' && task.final_output && (
              <Card className="border-emerald-500/30">
                <CardHeader>
                  <div className="flex items-center gap-2">
                    <Sparkles className="w-4 h-4 text-emerald-400" />
                    <CardTitle className="text-base text-emerald-400">Report Complete</CardTitle>
                  </div>
                </CardHeader>
                <div className="px-5 pb-5">
                  <div className="prose prose-invert prose-sm max-w-none">
                    <pre className="text-sm text-slate-200 whitespace-pre-wrap font-sans leading-relaxed">
                      {task.final_output}
                    </pre>
                  </div>
                </div>
              </Card>
            )}

            {/* Failed state */}
            {task.status === 'failed' && (
              <div className="flex items-start gap-3 px-4 py-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-rose-400 text-sm">
                <XCircle className="w-4 h-4 mt-0.5 flex-shrink-0" />
                <div>
                  <p className="font-medium">Pipeline failed</p>
                  {task.error && <p className="mt-1 text-xs opacity-75">{task.error}</p>}
                </div>
              </div>
            )}

            {/* Live polling indicator */}
            {isRunning && (
              <div className="flex items-center gap-2 text-xs text-slate-500">
                <Clock className="w-3.5 h-3.5" />
                <span>Polling for updates every {POLL_INTERVAL_MS / 1000}s…</span>
                <div className="w-1.5 h-1.5 rounded-full bg-cyan-400 animate-pulse" />
              </div>
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}
