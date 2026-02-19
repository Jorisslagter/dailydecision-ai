import { useCallback, useEffect, useRef, useState } from 'react'

interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  streaming?: boolean
}

interface ChatPanelProps {
  ws: {
    connected: boolean
    subscribe: (channel: string, listener: (data: unknown) => void) => () => void
    send: (data: Record<string, unknown>) => void
  }
  onMinimize: () => void
  onClose: () => void
}

export function ChatPanel({ ws, onMinimize, onClose }: ChatPanelProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([])
  const [input, setInput] = useState('')
  const [streaming, setStreaming] = useState(false)
  const sessionRef = useRef(`web-${Date.now()}`)
  const bottomRef = useRef<HTMLDivElement>(null)
  const inputRef = useRef<HTMLInputElement>(null)
  const streamBufferRef = useRef('')

  // Auto-scroll bij nieuwe berichten
  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages])

  // Luister op web_chat voor volledige responses
  useEffect(() => {
    return ws.subscribe('web_chat', (data: unknown) => {
      const msg = data as { session_id: string; content: string; done: boolean }
      if (msg.session_id !== sessionRef.current) return

      setMessages((prev) => {
        const filtered = prev.filter((m) => !m.streaming)
        return [
          ...filtered,
          { id: `resp-${Date.now()}`, role: 'assistant', content: msg.content },
        ]
      })
      setStreaming(false)
      streamBufferRef.current = ''
    })
  }, [ws])

  // Luister op tokens voor streaming
  useEffect(() => {
    return ws.subscribe('tokens', (data: unknown) => {
      const token = (data as { token: string }).token
      if (!streaming) return

      streamBufferRef.current += token
      const content = streamBufferRef.current

      setMessages((prev) => {
        const last = prev[prev.length - 1]
        if (last?.streaming) {
          return [...prev.slice(0, -1), { ...last, content }]
        }
        return [
          ...prev,
          { id: `stream-${Date.now()}`, role: 'assistant', content, streaming: true },
        ]
      })
    })
  }, [ws, streaming])

  const sendMessage = useCallback(() => {
    const text = input.trim()
    if (!text || !ws.connected) return

    setMessages((prev) => [
      ...prev,
      { id: `user-${Date.now()}`, role: 'user', content: text },
    ])
    setInput('')
    setStreaming(true)
    streamBufferRef.current = ''

    ws.send({
      action: 'chat',
      content: text,
      session_id: sessionRef.current,
    })

    inputRef.current?.focus()
  }, [input, ws])

  const handleKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      sendMessage()
    }
  }

  return (
    <div className="flex flex-col h-full bg-surface-1 border border-surface-3 rounded-lg overflow-hidden shadow-2xl">
      {/* Header -- draggable look */}
      <div className="flex items-center justify-between px-4 py-2.5 border-b border-surface-3 bg-surface-2/50 cursor-default select-none">
        <div className="flex items-center gap-2">
          <span className={`w-2 h-2 rounded-full ${ws.connected ? 'bg-green-500' : 'bg-red-500'}`} />
          <span className="text-sm font-medium text-gray-300">Cortex Chat</span>
          {streaming && <span className="text-xs text-gray-500">bezig...</span>}
        </div>
        <div className="flex items-center gap-1">
          <button
            onClick={onMinimize}
            className="w-6 h-6 flex items-center justify-center rounded text-gray-500 hover:text-gray-300 hover:bg-surface-3 transition-colors"
            title="Minimaliseer"
          >
            <svg width="12" height="2" viewBox="0 0 12 2" fill="currentColor"><rect width="12" height="2" rx="1" /></svg>
          </button>
          <button
            onClick={onClose}
            className="w-6 h-6 flex items-center justify-center rounded text-gray-500 hover:text-red-400 hover:bg-surface-3 transition-colors"
            title="Sluiten"
          >
            <svg width="10" height="10" viewBox="0 0 10 10" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round"><line x1="1" y1="1" x2="9" y2="9" /><line x1="9" y1="1" x2="1" y2="9" /></svg>
          </button>
        </div>
      </div>

      {/* Berichten */}
      <div className="flex-1 overflow-y-auto p-4 space-y-3 min-h-0">
        {messages.length === 0 && (
          <p className="text-xs text-gray-600 text-center mt-8">
            Stel een vraag aan Cortex...
          </p>
        )}
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex ${msg.role === 'user' ? 'justify-end' : 'justify-start'}`}
          >
            <div
              className={`max-w-[85%] rounded-lg px-3 py-2 text-sm ${
                msg.role === 'user'
                  ? 'bg-accent/20 text-gray-200'
                  : 'bg-surface-0 text-gray-300'
              }`}
            >
              <pre className="whitespace-pre-wrap font-sans text-sm leading-relaxed">
                {msg.content}
                {msg.streaming && (
                  <span className="inline-block w-1.5 h-4 bg-gray-400 animate-pulse ml-0.5 align-text-bottom" />
                )}
              </pre>
            </div>
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input */}
      <div className="border-t border-surface-3 p-3">
        <div className="flex gap-2">
          <input
            ref={inputRef}
            type="text"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder={ws.connected ? 'Typ een bericht...' : 'Niet verbonden'}
            disabled={!ws.connected}
            className="flex-1 bg-surface-0 border border-surface-3 rounded-lg px-3 py-2 text-sm text-gray-200 placeholder-gray-600 focus:outline-none focus:border-accent/40 disabled:opacity-50"
          />
          <button
            onClick={sendMessage}
            disabled={!ws.connected || !input.trim()}
            className="bg-accent/20 text-accent px-4 py-2 rounded-lg text-sm hover:bg-accent/30 disabled:opacity-50 disabled:cursor-not-allowed transition-colors"
          >
            Stuur
          </button>
        </div>
      </div>
    </div>
  )
}
