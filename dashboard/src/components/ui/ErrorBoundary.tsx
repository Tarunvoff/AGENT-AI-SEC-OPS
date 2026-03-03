import { Component, type ReactNode } from 'react'
import { AlertTriangle, RefreshCw } from 'lucide-react'

interface Props { children: ReactNode; fallback?: ReactNode }
interface State { hasError: boolean; error: Error | null }

export class ErrorBoundary extends Component<Props, State> {
  state: State = { hasError: false, error: null }

  static getDerivedStateFromError(error: Error): State {
    return { hasError: true, error }
  }

  handleReset = () => {
    this.setState({ hasError: false, error: null })
  }

  render() {
    if (this.state.hasError) {
      if (this.props.fallback) return this.props.fallback
      return (
        <div className="glass-card rounded-xl p-8 flex flex-col items-center gap-4 text-center border border-rose-500/20">
          <div className="w-12 h-12 rounded-xl bg-rose-500/10 flex items-center justify-center">
            <AlertTriangle className="w-6 h-6 text-rose-400" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-rose-400 mb-1">Component Error</h3>
            <p className="text-xs text-slate-500 font-mono max-w-xs">
              {this.state.error?.message || 'An unexpected error occurred'}
            </p>
          </div>
          <button
            onClick={this.handleReset}
            className="flex items-center gap-2 text-xs text-slate-400 hover:text-slate-200 transition-colors border border-[#1a1f2e] rounded-lg px-3 py-1.5"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Retry
          </button>
        </div>
      )
    }
    return this.props.children
  }
}

// ─── Inline API error display ─────────────────────────────────────────────────
export function ApiError({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="glass-card rounded-xl p-5 flex items-center justify-between border border-rose-500/20">
      <div className="flex items-center gap-3">
        <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0" />
        <span className="text-sm text-rose-400">{message}</span>
      </div>
      {onRetry && (
        <button
          onClick={onRetry}
          className="text-xs text-slate-400 hover:text-slate-200 transition-colors flex items-center gap-1.5"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Retry
        </button>
      )}
    </div>
  )
}

// ─── Empty state ──────────────────────────────────────────────────────────────
export function EmptyState({ message, icon: Icon }: { message: string; icon?: React.ComponentType<{ className?: string }> }) {
  return (
    <div className="flex flex-col items-center gap-3 py-12 text-slate-600">
      {Icon && <Icon className="w-8 h-8 opacity-40" />}
      <span className="text-sm">{message}</span>
    </div>
  )
}
