import { useState } from 'react'
import { Route, Routes } from 'react-router-dom'
import { Sidebar } from './components/layout/Sidebar'
import { ChatPanel } from './components/chat/ChatPanel'
import { useWebSocket } from './hooks/useWebSocket'
import { DashboardPage } from './pages/DashboardPage'
import { DebugPage } from './pages/DebugPage'
import { SessionsPage } from './pages/SessionsPage'
import { CbsPage } from './pages/CbsPage'
import { DatabasePage } from './pages/DatabasePage'
import { ConnectorsPage } from './pages/ConnectorsPage'
import { NodesPage } from './pages/NodesPage'

type ChatState = 'closed' | 'minimized' | 'open'

export default function App() {
  const ws = useWebSocket()
  const [chat, setChat] = useState<ChatState>('closed')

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
            <Route path="/connectors" element={<ConnectorsPage />} />
            <Route path="/nodes" element={<NodesPage />} />
          </Routes>
        </main>
      </div>

      {/* Floating chat window -- rechtsonder */}
      {chat === 'open' && (
        <div className="fixed bottom-6 right-6 w-96 h-[32rem] z-50">
          <ChatPanel
            ws={ws}
            onMinimize={() => setChat('minimized')}
            onClose={() => setChat('closed')}
          />
        </div>
      )}

      {/* Minimized balk -- rechtsonder */}
      {chat === 'minimized' && (
        <button
          onClick={() => setChat('open')}
          className="fixed bottom-6 right-6 z-50 bg-surface-1 border border-surface-3 rounded-lg px-4 py-2.5 shadow-2xl flex items-center gap-2 hover:bg-surface-2 transition-colors"
        >
          <span className={`w-2 h-2 rounded-full ${ws.connected ? 'bg-green-500' : 'bg-red-500'}`} />
          <span className="text-sm text-gray-300">Cortex Chat</span>
        </button>
      )}

      {/* FAB knop -- als chat gesloten is */}
      {chat === 'closed' && (
        <button
          onClick={() => setChat('open')}
          className="fixed bottom-6 right-6 z-50 w-12 h-12 bg-accent/20 border border-accent/30 rounded-full shadow-2xl flex items-center justify-center hover:bg-accent/30 transition-colors group"
          title="Open chat"
        >
          <svg
            width="20"
            height="20"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            strokeLinejoin="round"
            className="text-accent group-hover:scale-110 transition-transform"
          >
            <path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z" />
          </svg>
        </button>
      )}
    </div>
  )
}
