import { useState } from 'react'
import { useApi, apiPatch, apiPost } from '../hooks/useApi'
import { StatusBadge } from '../components/shared/StatusBadge'
import type { Connection } from '../types/api'

interface ConnectionsData {
  agents: Record<string, unknown>
  connections: Connection[]
}

const ADAPTER_COLORS: Record<string, string> = {
  cli: 'info',
  discord: 'info',
  whatsapp: 'success',
  web: 'warning',
  gmail: 'error',
}

const ADAPTER_TYPES = ['cli', 'discord', 'whatsapp', 'web', 'gmail']

export function ConnectorsPage() {
  const { data, loading, error, refetch } = useApi<ConnectionsData>('/api/connectors')
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const [editingSettings, setEditingSettings] = useState<Record<string, Record<string, string>>>({})
  const [saving, setSaving] = useState<string | null>(null)
  const [showModal, setShowModal] = useState(false)

  async function toggleEnabled(conn: Connection) {
    setSaving(conn.id)
    try {
      await apiPatch(`/api/connectors/${conn.id}`, { enabled: !conn.enabled })
      refetch()
    } catch (e) {
      alert(`Fout: ${e instanceof Error ? e.message : e}`)
    } finally {
      setSaving(null)
    }
  }

  async function saveSettings(conn: Connection) {
    const edits = editingSettings[conn.id]
    if (!edits) return
    setSaving(conn.id)
    try {
      await apiPatch(`/api/connectors/${conn.id}`, { settings: edits })
      setEditingSettings((prev) => {
        const next = { ...prev }
        delete next[conn.id]
        return next
      })
      refetch()
    } catch (e) {
      alert(`Fout: ${e instanceof Error ? e.message : e}`)
    } finally {
      setSaving(null)
    }
  }

  if (loading) return <div className="text-gray-500">Laden...</div>
  if (error && !data) {
    return (
      <div className="text-center py-16">
        <p className="text-gray-500 text-sm mb-2">Connectors niet beschikbaar</p>
        <code className="text-xs text-accent bg-surface-1 border border-surface-3 px-3 py-1 rounded">
          uv run python -m cortexbot serve
        </code>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-bold text-gray-200">Connectors</h2>
        <button
          onClick={() => setShowModal(true)}
          className="text-xs bg-accent/15 border border-accent/30 text-accent px-3 py-1.5 rounded hover:bg-accent/25 transition-colors"
        >
          + Toevoegen
        </button>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {data?.connections.map((conn) => {
          const isExpanded = expandedId === conn.id
          const edits = editingSettings[conn.id]
          const isSaving = saving === conn.id

          return (
            <div
              key={conn.id}
              className="bg-surface-1 border border-surface-3 rounded-lg p-4 space-y-3"
            >
              {/* Header */}
              <div className="flex items-center gap-3">
                <StatusBadge variant={ADAPTER_COLORS[conn.adapter_type] as 'info' | 'success' | 'warning' | 'error'}>
                  {conn.adapter_type}
                </StatusBadge>
                <div className="flex-1 min-w-0">
                  <div className="text-sm font-medium text-gray-200 truncate">{conn.id}</div>
                  <div className="text-xs text-gray-500">agent: {conn.agent}</div>
                </div>
                {/* Enabled toggle */}
                <button
                  onClick={() => toggleEnabled(conn)}
                  disabled={isSaving}
                  title={conn.enabled ? 'Uitschakelen' : 'Inschakelen'}
                  className={`relative w-10 h-5 rounded-full transition-colors ${
                    conn.enabled ? 'bg-success/60' : 'bg-surface-3'
                  } ${isSaving ? 'opacity-50 cursor-not-allowed' : ''}`}
                >
                  <span
                    className={`absolute top-0.5 left-0.5 w-4 h-4 rounded-full bg-white transition-transform ${
                      conn.enabled ? 'translate-x-5' : 'translate-x-0'
                    }`}
                  />
                </button>
              </div>

              {/* Scope + permissions */}
              <div className="flex flex-wrap gap-2 text-xs text-gray-500">
                <span>scope: <span className="text-gray-400">{conn.scope}</span></span>
                <span>interrupt: <span className="text-gray-400">{conn.interrupt_policy}</span></span>
                {Object.entries(conn.permissions)
                  .filter(([, v]) => v)
                  .map(([k]) => (
                    <span key={k} className="bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">{k}</span>
                  ))}
              </div>

              {/* Settings toggle */}
              {Object.keys(conn.settings).length > 0 && (
                <div>
                  <button
                    onClick={() => setExpandedId(isExpanded ? null : conn.id)}
                    className="text-xs text-gray-500 hover:text-gray-300 transition-colors"
                  >
                    {isExpanded ? '- Instellingen verbergen' : '+ Instellingen'}
                  </button>

                  {isExpanded && (
                    <div className="mt-2 space-y-1.5">
                      {Object.entries(conn.settings).map(([key, value]) => {
                        const strVal = Array.isArray(value)
                          ? JSON.stringify(value)
                          : String(value ?? '')
                        const currentVal = edits?.[key] ?? strVal
                        return (
                          <div key={key} className="flex items-center gap-2">
                            <span className="text-xs text-gray-500 w-36 shrink-0 truncate">{key}</span>
                            <input
                              type="text"
                              value={currentVal}
                              onChange={(e) =>
                                setEditingSettings((prev) => ({
                                  ...prev,
                                  [conn.id]: { ...(prev[conn.id] ?? {}), [key]: e.target.value },
                                }))
                              }
                              className="flex-1 text-xs bg-surface-0 border border-surface-3 rounded px-2 py-1 text-gray-300 focus:outline-none focus:border-accent/50"
                            />
                          </div>
                        )
                      })}
                      {edits && (
                        <div className="flex gap-2 pt-1">
                          <button
                            onClick={() => saveSettings(conn)}
                            disabled={isSaving}
                            className="text-xs bg-accent/15 border border-accent/30 text-accent px-3 py-1 rounded hover:bg-accent/25 disabled:opacity-50"
                          >
                            Opslaan
                          </button>
                          <button
                            onClick={() =>
                              setEditingSettings((prev) => {
                                const next = { ...prev }
                                delete next[conn.id]
                                return next
                              })
                            }
                            className="text-xs text-gray-500 hover:text-gray-300 px-2 py-1"
                          >
                            Annuleren
                          </button>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </div>
          )
        })}
      </div>

      {showModal && (
        <AddConnectorModal
          agents={Object.keys(data?.agents ?? {})}
          onClose={() => setShowModal(false)}
          onCreated={() => {
            setShowModal(false)
            refetch()
          }}
        />
      )}
    </div>
  )
}

function AddConnectorModal({
  agents,
  onClose,
  onCreated,
}: {
  agents: string[]
  onClose: () => void
  onCreated: () => void
}) {
  const [form, setForm] = useState({
    id: '',
    adapter_type: 'discord',
    agent: agents[0] ?? 'main',
    settings: '{}',
  })
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  function isValidJson(s: string) {
    try {
      JSON.parse(s)
      return true
    } catch {
      return false
    }
  }

  async function submit() {
    if (!isValidJson(form.settings)) {
      setError('Settings bevat geen geldig JSON')
      return
    }
    setSaving(true)
    setError(null)
    try {
      await apiPost('/api/connectors', {
        ...form,
        settings: JSON.parse(form.settings),
      })
      onCreated()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Onbekende fout')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50">
      <div className="bg-surface-1 border border-surface-3 rounded-lg p-6 w-full max-w-md space-y-4">
        <h3 className="text-sm font-bold text-gray-200">Nieuwe connector</h3>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">ID</span>
          <input
            type="text"
            value={form.id}
            onChange={(e) => setForm({ ...form, id: e.target.value })}
            placeholder="bijv. discord-dev"
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none focus:border-accent/50"
          />
        </label>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">Adapter type</span>
          <select
            value={form.adapter_type}
            onChange={(e) => setForm({ ...form, adapter_type: e.target.value })}
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none"
          >
            {ADAPTER_TYPES.map((t) => (
              <option key={t} value={t}>{t}</option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">Agent</span>
          <select
            value={form.agent}
            onChange={(e) => setForm({ ...form, agent: e.target.value })}
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none"
          >
            {agents.map((a) => (
              <option key={a} value={a}>{a}</option>
            ))}
          </select>
        </label>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">
            Settings (JSON){' '}
            {!isValidJson(form.settings) && (
              <span className="text-danger text-xs">ongeldige JSON</span>
            )}
          </span>
          <textarea
            value={form.settings}
            onChange={(e) => setForm({ ...form, settings: e.target.value })}
            rows={4}
            className="w-full text-xs bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-300 font-mono focus:outline-none focus:border-accent/50"
          />
        </label>

        {error && <p className="text-xs text-danger">{error}</p>}

        <div className="flex gap-3 pt-1">
          <button
            onClick={submit}
            disabled={saving || !isValidJson(form.settings)}
            className="text-sm bg-accent/15 border border-accent/30 text-accent px-4 py-1.5 rounded hover:bg-accent/25 disabled:opacity-50"
          >
            {saving ? 'Aanmaken...' : 'Aanmaken'}
          </button>
          <button
            onClick={onClose}
            className="text-sm text-gray-500 hover:text-gray-300 px-3 py-1.5"
          >
            Annuleren
          </button>
        </div>
      </div>
    </div>
  )
}
