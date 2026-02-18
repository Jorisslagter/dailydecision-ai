import { useCallback, useEffect, useRef, useState } from 'react'
import { EventInjector } from '../components/shared/EventInjector'
import type { DebugEvent, ToolEvent, TaskEvent } from '../types/ws'

interface WsProps {
  connected: boolean
  subscribe: (channel: string, listener: (data: unknown) => void) => () => void
}

interface FeedItem {
  id: number
  ts: number
  type: 'debug' | 'tool' | 'task' | 'thinking'
  data: DebugEvent | ToolEvent | TaskEvent | { label: string | null }
}

const MODULE_COLORS: Record<string, string> = {
  Amygdala: 'text-red-400',
  Router: 'text-blue-400',
  Hippocampus: 'text-purple-400',
  LLM: 'text-yellow-400',
  CBS: 'text-cyan-400',
  Hormonal: 'text-pink-400',
  Cerebellum: 'text-green-400',
  Strategy: 'text-orange-400',
  Skills: 'text-teal-400',
  Planner: 'text-indigo-400',
}

let nextId = 0

export function DebugPage({ ws }: { ws: WsProps }) {
  const [items, setItems] = useState<FeedItem[]>([])
  const [filter, setFilter] = useState('')
  const [autoScroll, setAutoScroll] = useState(true)
  const [tokenStream, setTokenStream] = useState('')
  const feedRef = useRef<HTMLDivElement>(null)

  const addItem = useCallback((type: FeedItem['type'], data: FeedItem['data']) => {
    setItems((prev) => {
      const next = [...prev, { id: nextId++, ts: Date.now(), type, data }]
      return next.length > 500 ? next.slice(-400) : next
    })
  }, [])

  useEffect(() => {
    const unsubs = [
      ws.subscribe('debug', (d) => addItem('debug', d as DebugEvent)),
      ws.subscribe('tool', (d) => addItem('tool', d as ToolEvent)),
      ws.subscribe('task', (d) => addItem('task', d as TaskEvent)),
      ws.subscribe('thinking', (d) => addItem('thinking', d as { label: string | null })),
      ws.subscribe('tokens', (d) => {
        const { token } = d as { token: string }
        setTokenStream((prev) => {
          const next = prev + token
          return next.length > 2000 ? next.slice(-1500) : next
        })
      }),
    ]
    return () => unsubs.forEach((u) => u())
  }, [ws, addItem])

  // Auto-scroll
  useEffect(() => {
    if (autoScroll && feedRef.current) {
      feedRef.current.scrollTop = feedRef.current.scrollHeight
    }
  }, [items, autoScroll])

  const filtered = filter
    ? items.filter((item) => {
        if (item.type === 'debug') {
          const d = item.data as DebugEvent
          return d.module.toLowerCase().includes(filter.toLowerCase()) ||
            d.message.toLowerCase().includes(filter.toLowerCase())
        }
        return true
      })
    : items

  return (
    <div className="space-y-4 h-[calc(100vh-3rem)] flex flex-col">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-bold text-gray-200">Debug Feed</h2>
        <div className="flex items-center gap-3">
          <input
            type="text"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
            placeholder="Filter op module..."
            className="bg-surface-1 border border-surface-3 rounded px-3 py-1 text-xs text-gray-200 placeholder-gray-600 focus:border-accent focus:outline-none w-48"
          />
          <label className="flex items-center gap-1.5 text-xs text-gray-400">
            <input
              type="checkbox"
              checked={autoScroll}
              onChange={(e) => setAutoScroll(e.target.checked)}
              className="accent-accent"
            />
            Auto-scroll
          </label>
          <button
            onClick={() => { setItems([]); setTokenStream('') }}
            className="text-xs text-gray-500 hover:text-gray-300"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Token stream */}
      {tokenStream && (
        <div className="bg-surface-1 border border-surface-3 rounded-lg p-3">
          <div className="text-xs text-gray-500 mb-1">Token Stream</div>
          <div className="text-sm text-gray-300 whitespace-pre-wrap max-h-24 overflow-auto">
            {tokenStream}
          </div>
        </div>
      )}

      {/* Debug feed */}
      <div
        ref={feedRef}
        className="flex-1 bg-surface-1 border border-surface-3 rounded-lg p-3 overflow-auto"
      >
        {filtered.length === 0 ? (
          <p className="text-sm text-gray-500">Wacht op events...</p>
        ) : (
          <div className="space-y-0.5">
            {filtered.map((item) => (
              <FeedEntry key={item.id} item={item} />
            ))}
          </div>
        )}
      </div>

      {/* Event injector */}
      <EventInjector />
    </div>
  )
}

function FeedEntry({ item }: { item: FeedItem }) {
  const time = new Date(item.ts).toLocaleTimeString('nl-NL', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  })

  if (item.type === 'debug') {
    const d = item.data as DebugEvent
    const color = MODULE_COLORS[d.module] || 'text-gray-400'
    return (
      <div className="flex gap-2 text-xs font-mono">
        <span className="text-gray-600 w-16 shrink-0">{time}</span>
        <span className={`w-24 shrink-0 ${color}`}>{d.module}</span>
        <span className="text-gray-300 flex-1">{d.message}</span>
        {d.elapsed_ms != null && (
          <span className="text-gray-600 shrink-0">{d.elapsed_ms}ms</span>
        )}
      </div>
    )
  }

  if (item.type === 'tool') {
    const d = item.data as ToolEvent
    return (
      <div className="bg-surface-2 rounded p-2 my-1">
        <div className="flex items-center gap-2 text-xs">
          <span className="text-gray-600">{time}</span>
          <span className="text-accent font-semibold">TOOL</span>
          <span className="text-gray-200">{d.name}</span>
        </div>
        {d.arguments && Object.keys(d.arguments).length > 0 && (
          <pre className="text-xs text-gray-500 mt-1 ml-20 truncate">
            {JSON.stringify(d.arguments)}
          </pre>
        )}
        {d.result && (
          <div className="text-xs text-gray-500 mt-1 ml-20 truncate max-w-xl">
            {d.result}
          </div>
        )}
      </div>
    )
  }

  if (item.type === 'task') {
    const d = item.data as TaskEvent
    return (
      <div className="flex gap-2 text-xs font-mono bg-accent/10 rounded px-2 py-1 my-1">
        <span className="text-gray-600 w-16 shrink-0">{time}</span>
        <span className="text-accent font-semibold w-24 shrink-0">TASK</span>
        <span className="text-gray-200">{d.description}</span>
        <span className="text-gray-500 shrink-0">{d.source}</span>
      </div>
    )
  }

  if (item.type === 'thinking') {
    const d = item.data as { label: string | null }
    return (
      <div className="flex gap-2 text-xs font-mono text-gray-600">
        <span className="w-16 shrink-0">{time}</span>
        <span className="w-24 shrink-0">THINKING</span>
        <span>{d.label ?? 'done'}</span>
      </div>
    )
  }

  return null
}
