import { clsx, type ClassValue } from 'clsx'
import { twMerge } from 'tailwind-merge'
import type { ThreatTier, ModelStatus, DriftStatus } from '@/types'

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs))
}

export function formatNumber(n: number, compact = false): string {
  if (compact && n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (compact && n >= 1_000) return `${(n / 1_000).toFixed(1)}K`
  return n.toLocaleString()
}

export function formatPercent(n: number, decimals = 1): string {
  return `${(n * 100).toFixed(decimals)}%`
}

export function formatMs(n: number): string {
  if (n >= 1000) return `${(n / 1000).toFixed(1)}s`
  return `${n.toFixed(0)}ms`
}

export function formatUptime(seconds: number): string {
  const d = Math.floor(seconds / 86400)
  const h = Math.floor((seconds % 86400) / 3600)
  const m = Math.floor((seconds % 3600) / 60)
  if (d > 0) return `${d}d ${h}h ${m}m`
  if (h > 0) return `${h}h ${m}m`
  return `${m}m`
}

export function formatRelative(ts: string): string {
  const diff = (Date.now() - new Date(ts).getTime()) / 1000
  if (diff < 60) return `${Math.floor(diff)}s ago`
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`
  if (diff < 86400) return `${Math.floor(diff / 3600)}h ago`
  return `${Math.floor(diff / 86400)}d ago`
}

export function tierColor(tier: ThreatTier): string {
  const map: Record<ThreatTier, string> = {
    CRITICAL: '#ff2d6d',
    HIGH:     '#ff7800',
    MEDIUM:   '#ffb800',
    LOW:      '#00d4ff',
    SAFE:     '#00ff8c',
  }
  return map[tier] ?? '#94a3b8'
}

export function tierClass(tier: ThreatTier): string {
  const map: Record<ThreatTier, string> = {
    CRITICAL: 'tier-critical',
    HIGH:     'tier-high',
    MEDIUM:   'tier-medium',
    LOW:      'tier-low',
    SAFE:     'tier-safe',
  }
  return map[tier] ?? ''
}

export function scoreToTier(score: number): ThreatTier {
  if (score >= 0.85) return 'CRITICAL'
  if (score >= 0.65) return 'HIGH'
  if (score >= 0.45) return 'MEDIUM'
  if (score >= 0.25) return 'LOW'
  return 'SAFE'
}

export function scoreColor(score: number): string {
  return tierColor(scoreToTier(score))
}

export function modelStatusColor(s: ModelStatus): string {
  const map: Record<ModelStatus, string> = {
    HEALTHY:  '#00ff8c',
    LOADING:  '#ffb800',
    DEGRADED: '#ff7800',
    OFFLINE:  '#ff2d6d',
  }
  return map[s] ?? '#94a3b8'
}

export function driftStatusClass(s: DriftStatus): string {
  return s === 'STABLE' ? 'text-emerald-400' : s === 'DRIFT_DETECTED' ? 'text-amber-400' : 'text-rose-400'
}

export function truncate(str: string, max: number): string {
  return str.length > max ? `${str.slice(0, max)}…` : str
}
