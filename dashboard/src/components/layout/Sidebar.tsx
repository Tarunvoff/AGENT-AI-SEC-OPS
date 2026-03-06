import { NavLink } from 'react-router-dom'
import { motion } from 'framer-motion'
import {
  LayoutDashboard, Zap, Users, Activity, FlaskConical,
  BrainCircuit, GitBranch, Shield, ChevronRight, MessageSquareCode, Network
} from 'lucide-react'
import { cn } from '@/lib/utils'

const navItems = [
  { to: '/',           icon: LayoutDashboard, label: 'Command Center',    accent: 'cyan'    },
  { to: '/threats',    icon: Zap,             label: 'Live Threats',       accent: 'rose'    },
  { to: '/tenants',    icon: Users,           label: 'Tenant Control',     accent: 'violet'  },
  { to: '/drift',      icon: Activity,        label: 'Drift & Models',     accent: 'amber'   },
  { to: '/redteam',    icon: FlaskConical,    label: 'Red Team Lab',       accent: 'rose'    },
  { to: '/adaptive',   icon: BrainCircuit,    label: 'Adaptive Learning',  accent: 'emerald' },
  { to: '/pipeline',   icon: GitBranch,       label: 'Pipeline Status',    accent: 'cyan'    },
  { to: '/chat',       icon: MessageSquareCode, label: 'Secure Chat',       accent: 'violet'  },
  { to: '/tasks',      icon: Network,           label: 'Agent Pipeline',     accent: 'emerald' },
]

const accentStyles: Record<string, { active: string; dot: string; glow: string }> = {
  cyan:    { active: 'text-cyan-400 bg-cyan-500/10 border-l-cyan-400',    dot: 'bg-cyan-400',    glow: 'shadow-glow-cyan'    },
  rose:    { active: 'text-rose-400 bg-rose-500/10 border-l-rose-400',    dot: 'bg-rose-400',    glow: 'shadow-glow-rose'    },
  violet:  { active: 'text-violet-400 bg-violet-500/10 border-l-violet-400', dot: 'bg-violet-400', glow: 'shadow-glow-violet' },
  amber:   { active: 'text-amber-400 bg-amber-500/10 border-l-amber-400', dot: 'bg-amber-400',   glow: 'shadow-glow-amber'   },
  emerald: { active: 'text-emerald-400 bg-emerald-500/10 border-l-emerald-400', dot: 'bg-emerald-400', glow: 'shadow-glow-emerald' },
}

export function Sidebar() {
  return (
    <aside className="fixed left-0 top-0 h-screen w-64 flex flex-col z-50 bg-[#070810] border-r border-[#1a1f2e]">
      {/* Logo */}
      <div className="flex items-center gap-3 px-5 py-5 border-b border-[#1a1f2e]">
        <div className="relative w-8 h-8 flex items-center justify-center">
          <div className="absolute inset-0 rounded-lg bg-cyan-500/20 blur-sm" />
          <Shield className="relative w-5 h-5 text-glow-cyan" />
        </div>
        <div>
          <span className="text-sm font-bold tracking-wider text-white">AISecOps</span>
          <span className="block text-[10px] text-slate-500 uppercase tracking-widest">SOC Platform</span>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 overflow-y-auto py-4 px-2">
        <div className="text-[10px] uppercase tracking-widest text-slate-600 px-3 mb-3">Modules</div>
        <ul className="space-y-0.5">
          {navItems.map((item) => {
            const accent = accentStyles[item.accent]
            return (
              <li key={item.to}>
                <NavLink
                  to={item.to}
                  end={item.to === '/'}
                  className={({ isActive }) =>
                    cn(
                      'flex items-center gap-3 px-3 py-2.5 rounded-lg text-sm font-medium transition-all duration-200 border-l-2 border-transparent group',
                      isActive
                        ? cn(accent.active, 'border-l-2')
                        : 'text-slate-400 hover:text-slate-200 hover:bg-white/[0.03]'
                    )
                  }
                >
                  {({ isActive }) => (
                    <>
                      <item.icon
                        className={cn(
                          'w-4 h-4 transition-all duration-200',
                          isActive ? '' : 'group-hover:scale-110'
                        )}
                      />
                      <span className="flex-1">{item.label}</span>
                      {isActive && (
                        <motion.div
                          layoutId="nav-indicator"
                          className={cn('w-1.5 h-1.5 rounded-full', accent.dot)}
                          initial={false}
                          transition={{ type: 'spring', stiffness: 350, damping: 30 }}
                        />
                      )}
                      {!isActive && (
                        <ChevronRight className="w-3 h-3 opacity-0 group-hover:opacity-40 transition-opacity" />
                      )}
                    </>
                  )}
                </NavLink>
              </li>
            )
          })}
        </ul>
      </nav>

      {/* Footer */}
      <div className="px-4 py-4 border-t border-[#1a1f2e]">
        <div className="flex items-center gap-2 text-xs text-slate-600">
          <span className="status-dot-active" />
          <span>All systems operational</span>
        </div>
        <div className="mt-1 text-[10px] text-slate-700 font-mono">v2.4.1 · build 2026.03</div>
      </div>
    </aside>
  )
}
