import { forwardRef } from 'react'
import { motion } from 'framer-motion'
import { cn } from '@/lib/utils'
import { Loader2 } from 'lucide-react'

interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: 'primary' | 'secondary' | 'danger' | 'ghost' | 'outline'
  size?: 'sm' | 'md' | 'lg'
  loading?: boolean
  icon?: React.ReactNode
}

const variants = {
  primary:   'bg-cyan-500/90 hover:bg-cyan-500 text-black font-semibold shadow-glow-cyan',
  secondary: 'bg-violet-600/80 hover:bg-violet-600 text-white font-semibold shadow-glow-violet',
  danger:    'bg-rose-600/80 hover:bg-rose-600 text-white font-semibold shadow-glow-rose',
  ghost:     'bg-transparent hover:bg-white/[0.04] text-slate-400 hover:text-slate-200',
  outline:   'bg-transparent border border-[#1a1f2e] hover:border-cyan-500/40 text-slate-300 hover:text-white',
}

const sizes = {
  sm:  'text-xs px-3 py-1.5 rounded-lg',
  md:  'text-sm px-4 py-2.5 rounded-lg',
  lg:  'text-sm px-6 py-3 rounded-xl',
}

export const Button = forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant = 'outline', size = 'md', loading, icon, disabled, children, ...props }, ref) => (
    <motion.button
      ref={ref as React.Ref<HTMLButtonElement>}
      whileTap={{ scale: 0.97 }}
      whileHover={{ scale: 1.01 }}
      className={cn(
        'inline-flex items-center gap-2 transition-all duration-200 font-medium',
        'disabled:opacity-40 disabled:cursor-not-allowed disabled:pointer-events-none',
        variants[variant],
        sizes[size],
        className
      )}
      disabled={disabled || loading}
      {...(props as React.ComponentPropsWithoutRef<typeof motion.button>)}
    >
      {loading ? <Loader2 className="w-4 h-4 animate-spin" /> : icon}
      {children}
    </motion.button>
  )
)
Button.displayName = 'Button'
