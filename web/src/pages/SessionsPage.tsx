import { useState } from 'react'
import { useApi } from '../hooks/useApi'
import { StatusBadge } from '../components/shared/StatusBadge'
import type { Session, ConversationMessage } from '../types/api'

function formatUserId(userId: string | null, source: string): string {
  if (!userId) return ''
  // WhatsApp: strip @s.whatsapp.net suffix
  if (source.includes('whatsapp') && userId.includes('@')) {
    return userId.split('@')[0]
  }
  return userId
}

export function SessionsPage() {
  const { data: sessions, loading } = useApi<Session[]>('/api/sessions')
  const [selectedId, setSelectedId] = useState<string | null>(null)

  const selectedSession = sessions?.find((s) => s.id === selectedId) || null

  return (
    <div className="flex gap-6 h-[calc(100vh-3rem)]">
      {/* Session list */}
      <div className="w-80 shrink-0 flex flex-col">
        <h2 className="text-lg font-bold text-gray-200 mb-4">Sessions</h2>
        <div className="flex-1 overflow-auto space-y-1">
          {loading && <p className="text-sm text-gray-500">Laden...</p>}
          {sessions?.map((s) => {
            const displayUser = formatUserId(s.user_id, s.source)
            return (
              <button
                key={s.id}
                onClick={() => setSelectedId(s.id)}
                className={`w-full text-left p-3 rounded-lg transition-colors ${
                  selectedId === s.id
                    ? 'bg-accent/15 border border-accent/30'
                    : 'bg-surface-1 border border-surface-3 hover:border-surface-3/80'
                }`}
              >
                <div className="flex items-center justify-between">
                  {displayUser ? (
                    <span className="text-xs text-gray-200 font-medium truncate">{displayUser}</span>
                  ) : (
                    <span className="text-xs text-gray-400 font-mono truncate w-32">{s.id.slice(0, 16)}</span>
                  )}
                  <StatusBadge variant={s.status === 'active' ? 'active' : 'inactive'}>
                    {s.status}
                  </StatusBadge>
                </div>
                <div className="flex items-center gap-2 mt-1 text-xs text-gray-500">
                  <span>{s.source || 'cli'}</span>
                  <span>{s.message_count} msgs</span>
                  <span>{s.token_count.toLocaleString()}t</span>
                </div>
                <div className="text-xs text-gray-600 mt-0.5">
                  {new Date(s.last_active).toLocaleString('nl-NL')}
                </div>
              </button>
            )
          })}
          {sessions?.length === 0 && (
            <p className="text-sm text-gray-500">Geen sessies gevonden</p>
          )}
        </div>
      </div>

      {/* Chat viewer */}
      <div className="flex-1 flex flex-col">
        {selectedSession ? (
          <ChatViewer session={selectedSession} />
        ) : (
          <div className="flex-1 flex items-center justify-center text-gray-500 text-sm">
            Selecteer een sessie om de conversatie te bekijken
          </div>
        )}
      </div>
    </div>
  )
}

function ChatViewer({ session }: { session: Session }) {
  const { data: messages, loading } = useApi<ConversationMessage[]>(
    `/api/sessions/${session.id}/history`,
  )

  const displayUser = formatUserId(session.user_id, session.source)

  if (loading) return <div className="text-sm text-gray-500">Laden...</div>

  return (
    <div className="flex-1 flex flex-col min-h-0">
      {/* Session header */}
      <div className="bg-surface-1 border border-surface-3 rounded-lg p-3 mb-4 shrink-0">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3">
            {displayUser && (
              <span className="text-sm font-semibold text-gray-200">{displayUser}</span>
            )}
            <StatusBadge variant={session.status === 'active' ? 'active' : 'inactive'}>
              {session.status}
            </StatusBadge>
          </div>
          <span className="text-xs text-gray-500">{session.message_count} berichten</span>
        </div>
        <div className="flex flex-wrap gap-x-4 gap-y-1 mt-2 text-xs text-gray-500">
          <span>
            Source: <span className="text-gray-400">{session.source || 'cli'}</span>
          </span>
          {session.user_id && (
            <span>
              User ID: <span className="text-gray-400 font-mono">{session.user_id}</span>
            </span>
          )}
          <span>
            Sessie: <span className="text-gray-400 font-mono">{session.id.slice(0, 20)}</span>
          </span>
          <span>
            Gestart: <span className="text-gray-400">{new Date(session.started_at).toLocaleString('nl-NL')}</span>
          </span>
          <span>
            Tokens: <span className="text-gray-400">{session.token_count.toLocaleString()}</span>
          </span>
        </div>
      </div>

      {/* Messages */}
      <div className="flex-1 overflow-auto space-y-3 p-2">
        {messages?.map((msg) => (
          <ChatBubble key={msg.id} message={msg} />
        ))}
        {messages?.length === 0 && (
          <p className="text-sm text-gray-500">Geen berichten in deze sessie</p>
        )}
      </div>
    </div>
  )
}

function ChatBubble({ message }: { message: ConversationMessage }) {
  const isUser = message.role === 'user'
  const isTool = message.role === 'tool'
  const isSummary = message.role === 'summary'

  if (isSummary) {
    return (
      <div className="bg-accent/10 border border-accent/20 rounded-lg p-3 text-xs text-gray-400 italic">
        {message.content}
      </div>
    )
  }

  if (isTool) {
    return (
      <div className="bg-surface-2 rounded-lg p-3 mx-8">
        <div className="text-xs text-gray-500 mb-1">Tool Result</div>
        <pre className="text-xs text-gray-400 whitespace-pre-wrap max-h-40 overflow-auto">
          {message.content.slice(0, 500)}
          {message.content.length > 500 && '...'}
        </pre>
      </div>
    )
  }

  return (
    <div className={`flex ${isUser ? 'justify-end' : 'justify-start'}`}>
      <div
        className={`max-w-2xl rounded-lg p-3 text-sm ${
          isUser
            ? 'bg-accent/20 text-gray-200'
            : 'bg-surface-1 border border-surface-3 text-gray-300'
        }`}
      >
        <div className="flex items-center gap-2 mb-1">
          <span className="text-xs font-semibold text-gray-400">
            {isUser ? 'User' : 'Assistant'}
          </span>
          <span className="text-xs text-gray-600">
            {new Date(message.created_at).toLocaleTimeString('nl-NL')}
          </span>
          {message.token_count > 0 && (
            <span className="text-xs text-gray-600">{message.token_count}t</span>
          )}
        </div>
        <div className="whitespace-pre-wrap">{message.content}</div>
        {message.tool_calls && (
          <details className="mt-2">
            <summary className="text-xs text-gray-500 cursor-pointer">Tool calls</summary>
            <pre className="text-xs text-gray-500 mt-1 whitespace-pre-wrap">
              {message.tool_calls}
            </pre>
          </details>
        )}
      </div>
    </div>
  )
}
