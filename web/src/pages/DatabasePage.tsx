import { useState } from 'react'
import { useApi } from '../hooks/useApi'
import type { TableInfo, QueryResult } from '../types/api'

export function DatabasePage() {
  const { data: tables } = useApi<TableInfo[]>('/api/db/tables')
  const [sql, setSql] = useState('')
  const [result, setResult] = useState<QueryResult | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  const executeQuery = async (query?: string) => {
    const q = query || sql
    if (!q.trim()) return
    setLoading(true)
    setError(null)
    setResult(null)
    try {
      const res = await fetch(`/api/db/query?sql=${encodeURIComponent(q)}`)
      const json = await res.json()
      if (!res.ok) throw new Error(json.error)
      setResult(json)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Onbekende fout')
    } finally {
      setLoading(false)
    }
  }

  const browseTable = (name: string) => {
    const q = `SELECT * FROM ${name} ORDER BY rowid DESC LIMIT 50`
    setSql(q)
    executeQuery(q)
  }

  return (
    <div className="space-y-6 h-[calc(100vh-3rem)] flex flex-col">
      <h2 className="text-lg font-bold text-gray-200">Database Browser</h2>

      <div className="flex gap-6 flex-1 min-h-0">
        {/* Tabel lijst */}
        <div className="w-56 shrink-0 overflow-auto">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Tabellen</h3>
          <div className="space-y-0.5">
            {tables?.map((t) => (
              <button
                key={t.name}
                onClick={() => browseTable(t.name)}
                className="w-full flex items-center justify-between px-3 py-1.5 rounded text-xs hover:bg-surface-2 transition-colors text-left"
              >
                <span className="text-gray-300">{t.name}</span>
                <span className="text-gray-600">
                  {t.count >= 0 ? t.count : '?'}
                </span>
              </button>
            ))}
          </div>
        </div>

        {/* Query editor + resultaten */}
        <div className="flex-1 flex flex-col min-h-0">
          {/* Editor */}
          <div className="mb-4">
            <div className="flex gap-2">
              <textarea
                value={sql}
                onChange={(e) => setSql(e.target.value)}
                onKeyDown={(e) => {
                  if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') executeQuery()
                }}
                placeholder="SELECT * FROM cycles ORDER BY started_at DESC LIMIT 20"
                className="flex-1 bg-surface-1 border border-surface-3 rounded-lg p-3 text-sm text-gray-200 font-mono placeholder-gray-600 focus:border-accent focus:outline-none resize-none h-20"
              />
              <button
                onClick={() => executeQuery()}
                disabled={loading || !sql.trim()}
                className="bg-accent hover:bg-accent-dim text-white px-4 rounded-lg text-sm transition-colors disabled:opacity-50 self-end h-10"
              >
                {loading ? '...' : 'Run'}
              </button>
            </div>
            <div className="flex items-center gap-2 mt-1">
              <span className="text-xs text-gray-600">Cmd+Enter om uit te voeren</span>
              {result && (
                <span className="text-xs text-gray-500">
                  {result.count} rij{result.count !== 1 ? 'en' : ''} in {result.elapsed_ms}ms
                </span>
              )}
            </div>
          </div>

          {/* Error */}
          {error && (
            <div className="bg-danger/10 border border-danger/30 rounded-lg p-3 mb-4 text-sm text-danger">
              {error}
            </div>
          )}

          {/* Resultaten */}
          {result && result.rows.length > 0 && (
            <div className="flex-1 overflow-auto border border-surface-3 rounded-lg">
              <table className="w-full text-xs">
                <thead className="bg-surface-2 sticky top-0">
                  <tr>
                    {Object.keys(result.rows[0]).map((col) => (
                      <th
                        key={col}
                        className="text-left px-3 py-2 text-gray-400 font-medium border-b border-surface-3"
                      >
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {result.rows.map((row, i) => (
                    <tr
                      key={i}
                      className="border-b border-surface-3/50 hover:bg-surface-1/50"
                    >
                      {Object.values(row).map((val, j) => (
                        <td key={j} className="px-3 py-1.5 text-gray-300 max-w-xs truncate">
                          {val === null ? (
                            <span className="text-gray-600 italic">null</span>
                          ) : typeof val === 'object' ? (
                            JSON.stringify(val)
                          ) : (
                            String(val)
                          )}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {result && result.rows.length === 0 && (
            <p className="text-sm text-gray-500">Geen resultaten</p>
          )}
        </div>
      </div>
    </div>
  )
}
