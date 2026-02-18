import { useState } from 'react'
import { useApi, apiPost, apiDelete } from '../hooks/useApi'
import { StatusBadge } from '../components/shared/StatusBadge'
import type { MeshPeer, MeshNodeConfig } from '../types/api'

interface MeshData {
  node: MeshNodeConfig
  peers: MeshPeer[]
}

type SetupTab = 'android' | 'linux' | 'ssh' | 'sandbox'

function getScript(tab: SetupTab, nodeId: string, port: number, gitUrl: string): string {
  const clone = `git clone ${gitUrl} cortexbot && cd cortexbot`
  if (tab === 'android') {
    return `pkg update && pkg install python git
pip install uv
${clone}
uv sync
uv run python -m cortexbot mesh-server --id ${nodeId} --port ${port}`
  }
  if (tab === 'linux') {
    return `curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
${clone}
uv sync
uv run python -m cortexbot mesh-server --id ${nodeId} --port ${port}`
  }
  if (tab === 'ssh') {
    return `# Verbind via SSH met de doelserver, voer daarna uit:
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.local/bin/env
${clone}
uv sync
# Start als achtergrondproces:
nohup uv run python -m cortexbot mesh-server --id ${nodeId} --port ${port} &`
  }
  // sandbox (Docker container op deze machine)
  return `# 1. Maak sandbox aan met poort forwarding (via CortexBot: /sandbox)
#    manage_sandbox create name="${nodeId}" ports=["${port}:${port}"]
#
# 2. Installeer UV en clone de repo:
docker exec cortex-sandbox-${nodeId} sh -c "
  apt-get update -q && apt-get install -y -q git curl &&
  curl -LsSf https://astral.sh/uv/install.sh | sh &&
  . /root/.local/bin/env &&
  ${clone} &&
  uv sync
"
#
# 3. Start mesh server:
docker exec -d cortex-sandbox-${nodeId} sh -c "
  cd cortexbot && . /root/.local/bin/env &&
  uv run python -m cortexbot mesh-server --id ${nodeId} --port ${port}
"
#
# 4. Voeg toe aan mesh peers met hostname: localhost, port: ${port}`
}

export function NodesPage() {
  const { data, loading, error, refetch } = useApi<MeshData>('/api/mesh/nodes')
  const [pingingId, setPingingId] = useState<string | null>(null)
  const [pingResults, setPingResults] = useState<Record<string, string>>({})
  const [deletingId, setDeletingId] = useState<string | null>(null)
  const [showModal, setShowModal] = useState(false)
  const [setupTab, setSetupTab] = useState<SetupTab>('android')
  const [scriptNodeId, setScriptNodeId] = useState('mijn-node')
  const [scriptPort, setScriptPort] = useState(7200)
  const [gitUrl, setGitUrl] = useState('https://git.jorisslagter.nl/admin2024/cortexbot.git')
  const [copied, setCopied] = useState(false)

  async function ping(peer: MeshPeer) {
    setPingingId(peer.id)
    try {
      const result = await apiPost<{ id: string; status: string }>(`/api/mesh/nodes/${peer.id}/ping`, {})
      setPingResults((prev) => ({ ...prev, [peer.id]: result.status }))
    } catch {
      setPingResults((prev) => ({ ...prev, [peer.id]: 'offline' }))
    } finally {
      setPingingId(null)
    }
  }

  async function deletePeer(peerId: string) {
    if (!confirm(`Peer '${peerId}' verwijderen?`)) return
    setDeletingId(peerId)
    try {
      await apiDelete(`/api/mesh/nodes/${peerId}`)
      refetch()
    } catch (e) {
      alert(`Fout: ${e instanceof Error ? e.message : e}`)
    } finally {
      setDeletingId(null)
    }
  }

  function copyScript() {
    navigator.clipboard.writeText(getScript(setupTab, scriptNodeId, scriptPort, gitUrl))
    setCopied(true)
    setTimeout(() => setCopied(false), 2000)
  }

  if (loading) return <div className="text-gray-500">Laden...</div>
  if (error && !data) {
    return (
      <div className="text-center py-16">
        <p className="text-gray-500 text-sm mb-2">Mesh nodes niet beschikbaar</p>
        <code className="text-xs text-accent bg-surface-1 border border-surface-3 px-3 py-1 rounded">
          uv run python -m cortexbot serve
        </code>
      </div>
    )
  }

  const node = data?.node
  const peers = data?.peers ?? []

  return (
    <div className="space-y-6">
      <div className="flex items-center justify-between">
        <h2 className="text-lg font-bold text-gray-200">Nodes</h2>
        <button
          onClick={() => setShowModal(true)}
          className="text-xs bg-accent/15 border border-accent/30 text-accent px-3 py-1.5 rounded hover:bg-accent/25 transition-colors"
        >
          + Peer toevoegen
        </button>
      </div>

      {/* Deze node */}
      {node && (
        <div className="bg-surface-1 border border-accent/20 rounded-lg p-4">
          <div className="flex items-center gap-3 mb-3">
            <span className="w-2 h-2 rounded-full bg-success" />
            <h3 className="text-sm font-semibold text-gray-200">Deze node</h3>
            <StatusBadge variant="info">{node.role}</StatusBadge>
          </div>
          <div className="grid grid-cols-2 gap-2 text-xs mb-3">
            <div>
              <span className="text-gray-500">ID: </span>
              <span className="text-gray-300 font-mono">{node.id}</span>
            </div>
            <div>
              <span className="text-gray-500">Naam: </span>
              <span className="text-gray-300">{node.name}</span>
            </div>
            <div>
              <span className="text-gray-500">API port: </span>
              <span className="text-gray-300">{node.api_port}</span>
            </div>
          </div>
          <div className="flex flex-wrap gap-1">
            {node.capabilities.hardware.map((t) => (
              <span key={t} className="text-xs bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">hw: {t}</span>
            ))}
            {node.capabilities.services.map((t) => (
              <span key={t} className="text-xs bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">svc: {t}</span>
            ))}
            {node.capabilities.tags.map((t) => (
              <span key={t} className="text-xs bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">{t}</span>
            ))}
          </div>
        </div>
      )}

      {/* Peers */}
      <div>
        <h3 className="text-sm font-semibold text-gray-300 mb-3">Peers ({peers.length})</h3>
        {peers.length === 0 ? (
          <p className="text-sm text-gray-500">Geen peers geconfigureerd</p>
        ) : (
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
            {peers.map((peer) => {
              const liveStatus = pingResults[peer.id]
              const status = liveStatus ?? peer.status
              const statusColor =
                status === 'online' ? 'bg-success' : status === 'offline' ? 'bg-danger' : 'bg-gray-500'
              const isPinging = pingingId === peer.id
              const isDeleting = deletingId === peer.id

              return (
                <div key={peer.id} className="bg-surface-1 border border-surface-3 rounded-lg p-4 space-y-3">
                  <div className="flex items-center gap-3">
                    <span className={`w-2 h-2 rounded-full ${statusColor} shrink-0`} />
                    <div className="flex-1 min-w-0">
                      <div className="text-sm font-medium text-gray-200 truncate">{peer.id}</div>
                      <div className="text-xs text-gray-500 font-mono">
                        {peer.tailscale_hostname}:{peer.api_port}
                      </div>
                    </div>
                    <StatusBadge variant={status === 'online' ? 'success' : status === 'offline' ? 'error' : 'inactive'}>
                      {status}
                    </StatusBadge>
                  </div>

                  {peer.capabilities && (
                    <div className="flex flex-wrap gap-1">
                      {peer.capabilities.hardware?.map((t) => (
                        <span key={t} className="text-xs bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">hw: {t}</span>
                      ))}
                      {peer.capabilities.services?.map((t) => (
                        <span key={t} className="text-xs bg-surface-2 px-1.5 py-0.5 rounded text-gray-400">svc: {t}</span>
                      ))}
                    </div>
                  )}

                  {peer.last_seen && (
                    <div className="text-xs text-gray-600">
                      Laatste ping: {new Date(peer.last_seen).toLocaleString('nl-NL')}
                    </div>
                  )}

                  <div className="flex gap-2">
                    <button
                      onClick={() => ping(peer)}
                      disabled={isPinging}
                      className="text-xs bg-surface-2 border border-surface-3 text-gray-300 px-3 py-1 rounded hover:border-accent/30 disabled:opacity-50 transition-colors"
                    >
                      {isPinging ? 'Pingen...' : 'Ping'}
                    </button>
                    <button
                      onClick={() => deletePeer(peer.id)}
                      disabled={isDeleting}
                      className="text-xs text-danger/70 hover:text-danger px-2 py-1 disabled:opacity-50 transition-colors"
                    >
                      Verwijder
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>

      {/* Quick Setup */}
      <div className="bg-surface-1 border border-surface-3 rounded-lg p-4 space-y-4">
        <h3 className="text-sm font-semibold text-gray-300">Quick Setup</h3>

        {/* Git URL + Node ID + Port inputs */}
        <div className="space-y-2">
          <label className="block">
            <span className="text-xs text-gray-500 block mb-1">Git URL</span>
            <input
              type="text"
              value={gitUrl}
              onChange={(e) => setGitUrl(e.target.value)}
              placeholder="https://git.jorisslagter.nl/admin2024/cortexbot.git"
              className="w-full text-xs bg-surface-0 border border-surface-3 rounded px-2 py-1.5 text-gray-300 font-mono focus:outline-none focus:border-accent/50"
            />
          </label>
          <div className="flex gap-3">
            <label className="flex-1">
              <span className="text-xs text-gray-500 block mb-1">Node ID</span>
              <input
                type="text"
                value={scriptNodeId}
                onChange={(e) => setScriptNodeId(e.target.value)}
                className="w-full text-xs bg-surface-0 border border-surface-3 rounded px-2 py-1.5 text-gray-300 font-mono focus:outline-none focus:border-accent/50"
              />
            </label>
            <label className="w-28">
              <span className="text-xs text-gray-500 block mb-1">Port</span>
              <input
                type="number"
                value={scriptPort}
                onChange={(e) => setScriptPort(Number(e.target.value))}
                className="w-full text-xs bg-surface-0 border border-surface-3 rounded px-2 py-1.5 text-gray-300 font-mono focus:outline-none focus:border-accent/50"
              />
            </label>
          </div>
        </div>

        {/* Tabs */}
        <div className="flex gap-1 border-b border-surface-3 pb-0">
          {(['android', 'linux', 'ssh', 'sandbox'] as SetupTab[]).map((tab) => (
            <button
              key={tab}
              onClick={() => setSetupTab(tab)}
              className={`text-xs px-3 py-1.5 rounded-t transition-colors ${
                setupTab === tab
                  ? 'bg-surface-2 text-accent border-b-2 border-accent'
                  : 'text-gray-500 hover:text-gray-300'
              }`}
            >
              {tab === 'android' ? 'Android (Termux)' : tab === 'linux' ? 'Linux VPS' : tab === 'ssh' ? 'SSH Server' : 'Docker Sandbox'}
            </button>
          ))}
        </div>

        <div className="relative">
          <pre className="bg-surface-0 border border-surface-3 rounded p-3 text-xs text-gray-300 font-mono whitespace-pre overflow-x-auto">
            {getScript(setupTab, scriptNodeId, scriptPort, gitUrl)}
          </pre>
          <button
            onClick={copyScript}
            className="absolute top-2 right-2 text-xs bg-surface-2 border border-surface-3 text-gray-400 px-2 py-0.5 rounded hover:text-gray-200 transition-colors"
          >
            {copied ? 'Gekopieerd!' : 'Kopieer'}
          </button>
        </div>
      </div>

      {showModal && (
        <AddPeerModal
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

function AddPeerModal({ onClose, onCreated }: { onClose: () => void; onCreated: () => void }) {
  const [form, setForm] = useState({ id: '', tailscale_hostname: '', api_port: 7200 })
  const [error, setError] = useState<string | null>(null)
  const [saving, setSaving] = useState(false)

  async function submit() {
    setSaving(true)
    setError(null)
    try {
      await apiPost('/api/mesh/nodes', form)
      onCreated()
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Onbekende fout')
    } finally {
      setSaving(false)
    }
  }

  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center z-50">
      <div className="bg-surface-1 border border-surface-3 rounded-lg p-6 w-full max-w-sm space-y-4">
        <h3 className="text-sm font-bold text-gray-200">Peer toevoegen</h3>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">Node ID</span>
          <input
            type="text"
            value={form.id}
            onChange={(e) => setForm({ ...form, id: e.target.value })}
            placeholder="bijv. android-iris"
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none focus:border-accent/50"
          />
        </label>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">Tailscale hostname</span>
          <input
            type="text"
            value={form.tailscale_hostname}
            onChange={(e) => setForm({ ...form, tailscale_hostname: e.target.value })}
            placeholder="bijv. iris"
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none focus:border-accent/50"
          />
        </label>

        <label className="block">
          <span className="text-xs text-gray-500 block mb-1">API port</span>
          <input
            type="number"
            value={form.api_port}
            onChange={(e) => setForm({ ...form, api_port: Number(e.target.value) })}
            className="w-full text-sm bg-surface-0 border border-surface-3 rounded px-3 py-1.5 text-gray-200 focus:outline-none focus:border-accent/50"
          />
        </label>

        {error && <p className="text-xs text-danger">{error}</p>}

        <div className="flex gap-3 pt-1">
          <button
            onClick={submit}
            disabled={saving}
            className="text-sm bg-accent/15 border border-accent/30 text-accent px-4 py-1.5 rounded hover:bg-accent/25 disabled:opacity-50"
          >
            {saving ? 'Toevoegen...' : 'Toevoegen'}
          </button>
          <button onClick={onClose} className="text-sm text-gray-500 hover:text-gray-300 px-3 py-1.5">
            Annuleren
          </button>
        </div>
      </div>
    </div>
  )
}
