import { useState, useEffect, useCallback } from 'react'
import { motion } from 'framer-motion'
import {
  TrendingUp, Zap, Users, Clock, Shield, Activity, Target, BarChart2
} from 'lucide-react'
import { Card, CardHeader, CardTitle } from '@/components/ui/Card'
import { StatCard } from '@/components/ui/StatCard'
import { ThreatTrendChart, MultiTrendChart } from '@/components/charts/ThreatTrendChart'
import { TierPieChart } from '@/components/charts/TierPieChart'
import { ThreatHeatmap } from '@/components/charts/HeatmapChart'
import { LatencyBarChart, IntentBarChart } from '@/components/charts/LatencyChart'
import { FeatureRadarChart } from '@/components/charts/FeatureRadarChart'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import { MetricSkeleton, CardSkeleton } from '@/components/ui/Skeleton'
import { useSystemStore } from '@/store/useSystemStore'
import { usePolling } from '@/hooks/usePolling'
import { healthService } from '@/api'
import { formatMs, formatPercent } from '@/lib/utils'
import type { TrendPoint, TierDistribution, HeatmapCell, IntentBreakdown, ModelLatency } from '@/types'
import { mockTrendData, mockTierDistribution, mockHeatmap, mockIntentBreakdown, mockModelLatencies } from '@/mock/data'

const stagger = { hidden: {}, show: { transition: { staggerChildren: 0.06 } } }
const item = { hidden: { opacity: 0, y: 16 }, show: { opacity: 1, y: 0, transition: { duration: 0.4 } } }

export default function CommandCenter() {
  const { metrics, loading: sysLoading, fetchAll } = useSystemStore()
  const [trends, setTrends]     = useState<TrendPoint[]>(mockTrendData)
  const [tiers, setTiers]       = useState<TierDistribution[]>(mockTierDistribution)
  const [heatmap, setHeatmap]   = useState<HeatmapCell[]>(mockHeatmap)
  const [intents, setIntents]   = useState<IntentBreakdown[]>(mockIntentBreakdown)
  const [latency, setLatency]   = useState<ModelLatency[]>(mockModelLatencies)
  const [chartLoading, setChartLoading] = useState(true)

  const loadCharts = useCallback(async () => {
    try {
      const [t, d, h, i, l] = await Promise.all([
        healthService.getTrends(24),
        healthService.getTierDistribution(),
        healthService.getHeatmap(),
        healthService.getIntentBreakdown(),
        healthService.getModelLatencies(),
      ])
      setTrends(t); setTiers(d); setHeatmap(h); setIntents(i); setLatency(l)
    } catch { /* keep existing */ }
    finally { setChartLoading(false) }
  }, [])

  useEffect(() => { loadCharts() }, [loadCharts])

  // Refresh charts every 15s, KPIs via store every 10s
  usePolling(loadCharts, 15000)
  usePolling(fetchAll, 10000)

  return (
    <div>
      {/* Page Header */}
      <div className="mb-6">
        <h1 className="text-xl font-bold text-white tracking-tight flex items-center gap-2">
          <Shield className="w-5 h-5 text-cyan-400" />
          Command Center
        </h1>
        <p className="text-sm text-slate-500 mt-0.5">Real-time SOC overview — all platform signals</p>
      </div>

      {/* KPI Row */}
      <motion.div
        variants={stagger} initial="hidden" animate="show"
        className="grid grid-cols-2 lg:grid-cols-5 gap-4 mb-6"
      >
        {sysLoading ? (
          Array.from({ length: 5 }, (_, i) => <MetricSkeleton key={i} />)
        ) : (
          <>
            <motion.div variants={item}>
              <StatCard
                label="Total Requests"
                value={metrics?.total_requests ?? 1284732}
                format={(n) => n >= 1_000_000 ? `${(n/1_000_000).toFixed(2)}M` : n.toLocaleString()}
                accent="cyan" icon={<TrendingUp />}
                subtitle="all time"
              />
            </motion.div>
            <motion.div variants={item}>
              <StatCard
                label="Block Rate"
                value={Math.round((metrics?.block_rate ?? 0.143) * 1000)}
                format={(n) => `${(n / 10).toFixed(1)}%`}
                accent="rose" icon={<Shield />}
                subtitle="of all requests"
              />
            </motion.div>
            <motion.div variants={item}>
              <StatCard
                label="Avg Fusion Score"
                value={Math.round((metrics?.avg_fusion_score ?? 0.31) * 100)}
                format={(n) => `${(n / 100).toFixed(2)}`}
                accent="violet" icon={<Activity />}
                subtitle="network avg"
              />
            </motion.div>
            <motion.div variants={item}>
              <StatCard
                label="P95 Latency"
                value={metrics?.p95_latency_ms ?? 112}
                format={(n) => formatMs(n)}
                accent="amber" icon={<Clock />}
                subtitle="end-to-end"
              />
            </motion.div>
            <motion.div variants={item}>
              <StatCard
                label="Active Tenants"
                value={metrics?.active_tenants ?? 23}
                accent="emerald" icon={<Users />}
                subtitle="of 28 provisioned"
              />
            </motion.div>
          </>
        )}
      </motion.div>

      {/* Secondary KPIs */}
      <motion.div
        variants={stagger} initial="hidden" animate="show"
        className="grid grid-cols-3 gap-4 mb-6"
      >
        <motion.div variants={item}>
          <StatCard
            label="Req / Min"
            value={metrics?.requests_per_minute ?? 312}
            accent="cyan" icon={<Zap />}
            subtitle="live throughput"
          />
        </motion.div>
        <motion.div variants={item}>
          <StatCard
            label="Escalation Rate"
            value={Math.round((metrics?.escalation_rate ?? 0.028) * 10000)}
            format={(n) => formatPercent(n / 10000, 2)}
            accent="amber" icon={<Target />}
            subtitle="auto-escalated"
          />
        </motion.div>
        <motion.div variants={item}>
          <StatCard
            label="Uptime"
            value={Math.floor((metrics?.uptime_seconds ?? 864300) / 3600)}
            format={(n) => `${n}h`}
            accent="emerald" icon={<BarChart2 />}
            subtitle="continuous"
          />
        </motion.div>
      </motion.div>

      {/* Chart Grid Row 1 */}
      <div className="grid grid-cols-3 gap-4 mb-4">
        {/* Threat Score Trend */}
        <ErrorBoundary>
          <Card className="col-span-2" glow="cyan">
            <CardHeader>
              <CardTitle>Threat Score Trend</CardTitle>
              <span className="text-xs text-slate-500 font-mono">24h · 30min buckets</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={5} /> : <ThreatTrendChart data={trends} />}
          </Card>
        </ErrorBoundary>

        {/* Tier Distribution */}
        <ErrorBoundary>
          <Card glow="violet">
            <CardHeader>
              <CardTitle>Tier Distribution</CardTitle>
              <span className="text-xs text-slate-500 font-mono">24h</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={5} /> : <TierPieChart data={tiers} />}
          </Card>
        </ErrorBoundary>
      </div>

      {/* Chart Grid Row 2 */}
      <div className="grid grid-cols-2 gap-4 mb-4">
        {/* Request Volume */}
        <ErrorBoundary>
          <Card>
            <CardHeader>
              <CardTitle>Request Volume</CardTitle>
              <span className="text-xs text-slate-500 font-mono">requests vs blocks</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={4} /> : <MultiTrendChart data={trends} />}
          </Card>
        </ErrorBoundary>

        {/* Intent Breakdown */}
        <ErrorBoundary>
          <Card>
            <CardHeader>
              <CardTitle>Intent Breakdown</CardTitle>
              <span className="text-xs text-slate-500 font-mono">by category</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={5} /> : <IntentBarChart data={intents} />}
          </Card>
        </ErrorBoundary>
      </div>

      {/* Chart Grid Row 3 */}
      <div className="grid grid-cols-3 gap-4">
        {/* Threat Heatmap */}
        <ErrorBoundary>
          <Card className="col-span-2">
            <CardHeader>
              <CardTitle>Threat Heatmap</CardTitle>
              <span className="text-xs text-slate-500 font-mono">hour × day intensity</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={6} /> : <ThreatHeatmap data={heatmap} />}
          </Card>
        </ErrorBoundary>

        {/* Model Latency */}
        <ErrorBoundary>
          <Card>
            <CardHeader>
              <CardTitle>Model Latency</CardTitle>
              <span className="text-xs text-slate-500 font-mono">avg + p95</span>
            </CardHeader>
            {chartLoading ? <CardSkeleton rows={4} /> : <LatencyBarChart data={latency} />}
          </Card>
        </ErrorBoundary>
      </div>
    </div>
  )
}
