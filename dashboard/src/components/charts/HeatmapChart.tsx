import { useMemo } from 'react'
import type { HeatmapCell } from '@/types'

const DAYS   = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat']
const HOURS  = Array.from({ length: 24 }, (_, i) => i)

function lerp(a: number, b: number, t: number) { return a + (b - a) * t }

function heatColor(value: number, max: number): string {
  const t = Math.min(value / max, 1)
  if (t < 0.4) {
    // dark blue → cyan
    const u = t / 0.4
    const r = Math.round(lerp(10, 0, u))
    const g = Math.round(lerp(20, 150, u))
    const b = Math.round(lerp(40, 220, u))
    return `rgb(${r},${g},${b})`
  } else if (t < 0.7) {
    // cyan → amber
    const u = (t - 0.4) / 0.3
    const r = Math.round(lerp(0, 255, u))
    const g = Math.round(lerp(150, 184, u))
    const b = Math.round(lerp(220, 0, u))
    return `rgb(${r},${g},${b})`
  } else {
    // amber → rose
    const u = (t - 0.7) / 0.3
    const r = 255
    const g = Math.round(lerp(184, 45, u))
    const b = Math.round(lerp(0, 109, u))
    return `rgb(${r},${g},${b})`
  }
}

export function ThreatHeatmap({ data }: { data: HeatmapCell[] }) {
  const max = useMemo(() => Math.max(...data.map((d) => d.value), 1), [data])

  // Build lookup: day × hour → value
  const grid = useMemo(() => {
    const map: Record<string, number> = {}
    data.forEach((c) => { map[`${c.day}-${c.hour}`] = c.value })
    return map
  }, [data])

  const cellSize = 20
  const gap = 2

  return (
    <div className="overflow-x-auto">
      <div className="inline-block">
        <div className="flex">
          {/* Y-axis labels (days) */}
          <div className="flex flex-col gap-0.5 mr-2 pt-5">
            {DAYS.map((d) => (
              <div key={d} className="flex items-center justify-end h-5 text-[9px] text-slate-600 font-mono" style={{ height: cellSize + gap }}>
                {d}
              </div>
            ))}
          </div>

          {/* Grid */}
          <div>
            {/* X-axis (hours) */}
            <div className="flex mb-1">
              {HOURS.map((h) => (
                <div
                  key={h}
                  className="text-[9px] text-slate-600 font-mono text-center"
                  style={{ width: cellSize + gap, minWidth: cellSize + gap }}
                >
                  {h % 6 === 0 ? `${String(h).padStart(2, '0')}` : ''}
                </div>
              ))}
            </div>

            {DAYS.map((_, d) => (
              <div key={d} className="flex" style={{ gap }}>
                {HOURS.map((h) => {
                  const val = grid[`${d}-${h}`] ?? 0
                  const color = val > 0 ? heatColor(val, max) : 'rgba(255,255,255,0.04)'
                  const opacity = val > 0 ? 0.7 + (val / max) * 0.3 : 1
                  return (
                    <div
                      key={h}
                      className="rounded-sm transition-all duration-300 cursor-default hover:opacity-100 hover:scale-110"
                      style={{
                        width: cellSize,
                        height: cellSize,
                        marginBottom: gap,
                        backgroundColor: color,
                        opacity: val > 0 ? opacity : 1,
                        boxShadow: val > max * 0.7 ? `0 0 6px ${color}80` : undefined,
                      }}
                      title={`${DAYS[d]} ${String(h).padStart(2, '0')}:00 — ${val.toFixed(0)} threats`}
                    />
                  )
                })}
              </div>
            ))}
          </div>
        </div>

        {/* Legend */}
        <div className="flex items-center gap-2 mt-3 justify-end">
          <span className="text-[9px] text-slate-600 font-mono">Low</span>
          <div className="flex gap-px">
            {[0, 0.2, 0.4, 0.6, 0.8, 1].map((t) => (
              <div
                key={t}
                className="rounded-sm"
                style={{ width: 12, height: 12, backgroundColor: heatColor(t * max, max), opacity: 0.8 }}
              />
            ))}
          </div>
          <span className="text-[9px] text-slate-600 font-mono">High</span>
        </div>
      </div>
    </div>
  )
}
