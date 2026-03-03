/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        background: '#050508',
        surface: '#0a0b0f',
        'surface-2': '#0f1117',
        'surface-3': '#14161e',
        border: '#1a1f2e',
        'border-bright': '#252c3d',
        // Neon accent palette
        cyan:    { DEFAULT: '#00d4ff', dim: '#00a8cc', glow: 'rgba(0,212,255,0.3)' },
        violet:  { DEFAULT: '#7c3aed', bright: '#9d5eff', glow: 'rgba(124,58,237,0.3)' },
        emerald: { DEFAULT: '#00ff8c', dim: '#00cc70', glow: 'rgba(0,255,140,0.25)' },
        amber:   { DEFAULT: '#ffb800', dim: '#cc9200', glow: 'rgba(255,184,0,0.25)' },
        rose:    { DEFAULT: '#ff2d6d', dim: '#cc2257', glow: 'rgba(255,45,109,0.3)' },
        slate: {
          850: '#0f1117',
          900: '#0a0c12',
          950: '#050608',
        },
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', 'sans-serif'],
        mono: ['JetBrains Mono', 'Fira Code', 'monospace'],
      },
      boxShadow: {
        'glow-cyan':    '0 0 20px rgba(0,212,255,0.25), 0 0 60px rgba(0,212,255,0.08)',
        'glow-violet':  '0 0 20px rgba(124,58,237,0.25), 0 0 60px rgba(124,58,237,0.08)',
        'glow-emerald': '0 0 20px rgba(0,255,140,0.20), 0 0 60px rgba(0,255,140,0.06)',
        'glow-amber':   '0 0 20px rgba(255,184,0,0.20), 0 0 60px rgba(255,184,0,0.06)',
        'glow-rose':    '0 0 20px rgba(255,45,109,0.25), 0 0 60px rgba(255,45,109,0.08)',
        'glass':        '0 8px 32px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.04)',
        'card':         '0 4px 24px rgba(0,0,0,0.4), 0 1px 0 rgba(255,255,255,0.03)',
      },
      backgroundImage: {
        'grid-pattern': `
          linear-gradient(rgba(255,255,255,0.015) 1px, transparent 1px),
          linear-gradient(90deg, rgba(255,255,255,0.015) 1px, transparent 1px)
        `,
        'radial-glow': 'radial-gradient(ellipse at center, rgba(0,212,255,0.05) 0%, transparent 70%)',
        'gradient-cyber': 'linear-gradient(135deg, #050508 0%, #0a0c14 50%, #05080f 100%)',
      },
      backgroundSize: {
        'grid': '40px 40px',
      },
      animation: {
        'pulse-slow': 'pulse 3s ease-in-out infinite',
        'glow-pulse': 'glowPulse 2s ease-in-out infinite',
        'counter': 'counterUp 0.6s ease-out',
        'slide-in': 'slideIn 0.3s ease-out',
        'fade-in': 'fadeIn 0.4s ease-out',
        'scan-line': 'scanLine 3s linear infinite',
      },
      keyframes: {
        glowPulse: {
          '0%, 100%': { opacity: '0.8' },
          '50%': { opacity: '1' },
        },
        counterUp: {
          '0%': { transform: 'translateY(10px)', opacity: '0' },
          '100%': { transform: 'translateY(0)', opacity: '1' },
        },
        slideIn: {
          '0%': { transform: 'translateX(-10px)', opacity: '0' },
          '100%': { transform: 'translateX(0)', opacity: '1' },
        },
        fadeIn: {
          '0%': { opacity: '0' },
          '100%': { opacity: '1' },
        },
        scanLine: {
          '0%': { transform: 'translateY(-100%)' },
          '100%': { transform: 'translateY(200%)' },
        },
      },
    },
  },
  plugins: [],
}
