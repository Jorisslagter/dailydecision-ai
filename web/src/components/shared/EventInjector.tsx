import { useState } from 'react'
import { apiPost } from '../../hooks/useApi'

export function EventInjector() {
  const [content, setContent] = useState('')
  const [source, setSource] = useState('dashboard')
  const [status, setStatus] = useState<string | null>(null)

  const inject = async () => {
    if (!content.trim()) return
    try {
      const result = await apiPost<{ status: string; correlation_id: string }>(
        '/api/inject',
        { content, source },
      )
      setStatus(`Injected: ${result.correlation_id}`)
      setContent('')
      setTimeout(() => setStatus(null), 3000)
    } catch (e) {
      setStatus(`Fout: ${e instanceof Error ? e.message : 'onbekend'}`)
    }
  }

  return (
    <div className="bg-surface-2 rounded-lg p-4">
      <h3 className="text-sm font-semibold text-gray-300 mb-3">Event Injector</h3>
      <div className="flex gap-2">
        <select
          value={source}
          onChange={(e) => setSource(e.target.value)}
          className="bg-surface-0 border border-surface-3 rounded px-2 py-1.5 text-xs text-gray-300"
        >
          <option value="dashboard">dashboard</option>
          <option value="cli">cli</option>
          <option value="test">test</option>
        </select>
        <input
          type="text"
          value={content}
          onChange={(e) => setContent(e.target.value)}
          onKeyDown={(e) => e.key === 'Enter' && inject()}
          placeholder="Bericht om te injecteren..."
          className="flex-1 bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-sm text-gray-200 placeholder-gray-600 focus:border-accent focus:outline-none"
        />
        <button
          onClick={inject}
          className="bg-accent hover:bg-accent-dim text-white px-4 py-1.5 rounded text-sm transition-colors"
        >
          Inject
        </button>
      </div>
      {status && (
        <p className={`text-xs mt-2 ${status.startsWith('Fout') ? 'text-danger' : 'text-success'}`}>
          {status}
        </p>
      )}
    </div>
  )
}
