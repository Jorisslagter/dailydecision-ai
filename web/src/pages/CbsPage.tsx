import { useState } from 'react'
import { useApi, apiPost } from '../hooks/useApi'
import { StatusBadge } from '../components/shared/StatusBadge'
import type { CbsFlow, CbsActiveFlow } from '../types/api'

function timeAgo(iso: string | null): string {
  if (!iso) return ''
  const diff = Date.now() - new Date(iso).getTime()
  const mins = Math.floor(diff / 60000)
  if (mins < 1) return 'zojuist'
  if (mins < 60) return `${mins}m geleden`
  const hrs = Math.floor(mins / 60)
  if (hrs < 24) return `${hrs}u geleden`
  return `${Math.floor(hrs / 24)}d geleden`
}

function VariableList({ vars }: { vars: Record<string, unknown> }) {
  const entries = Object.entries(vars).filter(([, v]) => v !== '' && v !== 0 && v !== false && v !== null)
  if (entries.length === 0) return null
  return (
    <div className="flex flex-wrap gap-1 mt-2">
      {entries.map(([k, v]) => (
        <span key={k} className="text-xs bg-surface-0 text-gray-400 px-1.5 py-0.5 rounded">
          {k}: <span className="text-gray-300">{String(v)}</span>
        </span>
      ))}
    </div>
  )
}

export function CbsPage() {
  const { data: flows, loading: flowsLoading } = useApi<CbsFlow[]>('/api/cbs/flows')
  const { data: active, refetch: refetchActive } = useApi<CbsActiveFlow[]>('/api/cbs/active')
  const [dryRunResult, setDryRunResult] = useState<string | null>(null)
  const [dryRunning, setDryRunning] = useState(false)
  const [selectedFlow, setSelectedFlow] = useState<string | null>(null)
  const [cancelling, setCancelling] = useState<string | null>(null)

  const startDryRun = async (flowId: string) => {
    setDryRunning(true)
    setDryRunResult(null)
    try {
      const result = await apiPost<{ result: string }>('/api/cbs/dry-run', {
        flow_id: flowId,
        session_id: 'dashboard-dry-run',
      })
      setDryRunResult(result.result)
      refetchActive()
    } catch (e) {
      setDryRunResult(`Fout: ${e instanceof Error ? e.message : 'onbekend'}`)
    } finally {
      setDryRunning(false)
    }
  }

  const cancelInstance = async (instanceId: string) => {
    setCancelling(instanceId)
    try {
      await apiPost('/api/cbs/cancel', { instance_id: instanceId })
      refetchActive()
    } catch {
      // Ignore
    } finally {
      setCancelling(null)
    }
  }

  // Groepeer active flows per flow_name voor overzicht
  const activeByFlow = (active || []).reduce<Record<string, CbsActiveFlow[]>>((acc, flow) => {
    const key = flow.flow_name || flow.flow_id
    if (!acc[key]) acc[key] = []
    acc[key].push(flow)
    return acc
  }, {})

  return (
    <div className="space-y-6">
      <h2 className="text-lg font-bold text-gray-200">CBS Flows</h2>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Flow definities */}
        <div>
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Flow Definities</h3>
          {flowsLoading && <p className="text-sm text-gray-500">Laden...</p>}
          {flows?.length === 0 && (
            <p className="text-sm text-gray-500">Geen flows geconfigureerd</p>
          )}
          <div className="space-y-2">
            {flows?.map((flow) => (
              <div
                key={flow.id}
                className={`bg-surface-1 border rounded-lg p-3 cursor-pointer transition-colors ${
                  selectedFlow === flow.id
                    ? 'border-accent/30'
                    : 'border-surface-3 hover:border-surface-3/80'
                }`}
                onClick={() => setSelectedFlow(selectedFlow === flow.id ? null : flow.id)}
              >
                <div className="flex items-center justify-between">
                  <div>
                    <span className="text-sm font-medium text-gray-200">{flow.name}</span>
                    <span className="text-xs text-gray-500 ml-2">{flow.id}</span>
                  </div>
                  <div className="flex gap-2">
                    <StatusBadge>{flow.steps.length} stappen</StatusBadge>
                    <button
                      onClick={(e) => { e.stopPropagation(); startDryRun(flow.id) }}
                      disabled={dryRunning}
                      className="text-xs bg-accent/20 text-accent px-2 py-0.5 rounded hover:bg-accent/30 disabled:opacity-50"
                    >
                      {dryRunning ? '...' : 'Dry Run'}
                    </button>
                  </div>
                </div>
                {flow.description && (
                  <p className="text-xs text-gray-500 mt-1">{flow.description}</p>
                )}

                {selectedFlow === flow.id && (
                  <div className="mt-3 space-y-2">
                    {/* Trigger */}
                    <div>
                      <div className="text-xs text-gray-500 mb-1">Trigger</div>
                      <div className="bg-surface-0 rounded p-2 text-xs space-y-1">
                        {flow.trigger.singleton && (
                          <StatusBadge variant="warning">singleton</StatusBadge>
                        )}
                        {flow.trigger.conditions.map((c, i) => (
                          <div key={i} className="text-gray-400">
                            <span className="text-gray-500">{c.type}:</span> {c.value}
                          </div>
                        ))}
                        {flow.trigger.conditions.length === 0 && (
                          <span className="text-gray-600">Geen condities</span>
                        )}
                      </div>
                    </div>
                    {/* Steps */}
                    <div>
                      <div className="text-xs text-gray-500 mb-1">Stappen</div>
                      <div className="space-y-1">
                        {flow.steps.map((step, i) => (
                          <div
                            key={step.id}
                            className="text-xs bg-surface-0 rounded p-2"
                          >
                            <div className="flex items-center gap-2">
                              <span className="text-gray-600 w-4">{i + 1}</span>
                              <span className="text-gray-200 font-medium">{step.id}</span>
                              {step.terminal && <StatusBadge variant="warning">terminal</StatusBadge>}
                            </div>
                            {step.prompt_injection && (
                              <div className="text-gray-500 mt-1 ml-6 truncate" title={step.prompt_injection}>
                                {step.prompt_injection.slice(0, 80)}
                                {step.prompt_injection.length > 80 && '...'}
                              </div>
                            )}
                            {step.transitions.length > 0 && (
                              <div className="ml-6 mt-1 text-gray-600">
                                {step.transitions.map((t, j) => (
                                  <span key={j} className="mr-2">
                                    -&gt; {t.goto}
                                    {t.when?.type && ` (${t.when.type}${t.when.pattern ? `: ${t.when.pattern}` : ''})`}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </div>
            ))}
          </div>
        </div>

        {/* Actieve flows + Dry Run result */}
        <div className="space-y-4">
          <div>
            <h3 className="text-sm font-semibold text-gray-300 mb-3">
              Actieve Flows
              {active && active.length > 0 && (
                <span className="ml-2 text-xs text-gray-500 font-normal">{active.length} actief</span>
              )}
            </h3>
            {active && active.length > 0 ? (
              <div className="space-y-3">
                {Object.entries(activeByFlow).map(([flowName, instances]) => (
                  <div key={flowName}>
                    <div className="text-xs text-gray-500 mb-1.5">{flowName} ({instances.length})</div>
                    <div className="space-y-2">
                      {instances.map((flow) => (
                        <div key={flow.instance_id} className="bg-surface-1 border border-surface-3 rounded-lg p-3">
                          <div className="flex items-center justify-between">
                            <div className="flex items-center gap-2">
                              <StatusBadge variant="active">actief</StatusBadge>
                              <span className="text-sm text-gray-200 font-medium">{flow.current_step}</span>
                            </div>
                            <button
                              onClick={() => cancelInstance(flow.instance_id)}
                              disabled={cancelling === flow.instance_id}
                              className="text-xs text-danger hover:text-danger/80 disabled:opacity-50 transition-colors"
                            >
                              {cancelling === flow.instance_id ? 'Annuleren...' : 'Annuleer'}
                            </button>
                          </div>

                          <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-gray-500">
                            <span>Sessie: <span className="text-gray-400">{flow.session_id.slice(0, 12)}</span></span>
                            <span>Stap-turns: <span className="text-gray-400">{flow.step_turns}</span></span>
                            <span>Totaal: <span className="text-gray-400">{flow.total_turns} turns</span></span>
                            {flow.started_at && (
                              <span>Gestart: <span className="text-gray-400">{timeAgo(flow.started_at)}</span></span>
                            )}
                          </div>

                          <VariableList vars={flow.variables} />

                          <div className="mt-2 text-xs text-gray-600 font-mono truncate" title={flow.instance_id}>
                            {flow.instance_id}
                          </div>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-sm text-gray-500">Geen actieve flows</p>
            )}
          </div>

          {/* Dry run result */}
          {dryRunResult && (
            <div className="bg-surface-1 border border-surface-3 rounded-lg p-4">
              <h3 className="text-sm font-semibold text-gray-300 mb-2">Dry Run Resultaat</h3>
              <pre className="text-xs text-gray-400 whitespace-pre-wrap">{dryRunResult}</pre>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
