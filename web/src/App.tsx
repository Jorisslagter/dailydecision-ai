import { Route, Routes } from 'react-router-dom'
import { Sidebar } from './components/layout/Sidebar'
import { useWebSocket } from './hooks/useWebSocket'
import { DashboardPage } from './pages/DashboardPage'
import { DebugPage } from './pages/DebugPage'
import { SessionsPage } from './pages/SessionsPage'
import { CbsPage } from './pages/CbsPage'
import { DatabasePage } from './pages/DatabasePage'

export default function App() {
  const ws = useWebSocket()

  return (
    <div className="flex min-h-screen">
      <Sidebar connected={ws.connected} />
      <div className="flex-1 flex flex-col overflow-hidden">
        {!ws.connected && (
          <div className="bg-warning/10 border-b border-warning/20 px-6 py-2 text-xs text-warning flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-warning animate-pulse" />
            Backend niet verbonden -- wacht op CortexBot serve mode op :8420
          </div>
        )}
        <main className="flex-1 p-6 overflow-auto">
          <Routes>
            <Route path="/" element={<DashboardPage ws={ws} />} />
            <Route path="/debug" element={<DebugPage ws={ws} />} />
            <Route path="/sessions" element={<SessionsPage />} />
            <Route path="/cbs" element={<CbsPage />} />
            <Route path="/database" element={<DatabasePage />} />
          </Routes>
        </main>
      </div>
    </div>
  )
}
