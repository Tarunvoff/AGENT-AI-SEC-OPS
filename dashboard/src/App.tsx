import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { AnimatePresence } from 'framer-motion'
import { Layout } from '@/components/layout/Layout'
import { ErrorBoundary } from '@/components/ui/ErrorBoundary'
import CommandCenter    from '@/pages/CommandCenter'
import LiveThreatMonitor from '@/pages/LiveThreatMonitor'
import TenantControl    from '@/pages/TenantControl'
import DriftIntelligence from '@/pages/DriftIntelligence'
import RedTeamLab       from '@/pages/RedTeamLab'
import AdaptiveLearning from '@/pages/AdaptiveLearning'
import PipelineStatus   from '@/pages/PipelineStatus'
import SecureChat       from '@/pages/SecureChat'
import TaskRunner       from '@/pages/TaskRunner'

export default function App() {
  return (
    <ErrorBoundary>
      <BrowserRouter>
        <AnimatePresence mode="wait">
          <Routes>
            <Route path="/" element={<Layout />}>
              <Route index         element={<CommandCenter />} />
              <Route path="threats"  element={<LiveThreatMonitor />} />
              <Route path="tenants"  element={<TenantControl />} />
              <Route path="drift"    element={<DriftIntelligence />} />
              <Route path="redteam"  element={<RedTeamLab />} />
              <Route path="adaptive" element={<AdaptiveLearning />} />
              <Route path="pipeline" element={<PipelineStatus />} />
              <Route path="chat"     element={<SecureChat />} />
              <Route path="tasks"    element={<TaskRunner />} />
              <Route path="*"        element={<Navigate to="/" replace />} />
            </Route>
          </Routes>
        </AnimatePresence>
      </BrowserRouter>
    </ErrorBoundary>
  )
}
