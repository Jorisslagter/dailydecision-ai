import { useEffect, useState } from 'react'
import { useApi } from '../hooks/useApi'
import { StatusBadge } from '../components/shared/StatusBadge'
import type { StatusData, HormonalState } from '../types/api'

interface WsProps {
  connected: boolean
  subscribe: (channel: string, listener: (data: unknown) => void) => () => void
}

const HORMONE_LABELS: Record<string, string> = {
  dopamine: 'DOP',
  serotonine: 'SER',
  noradrenaline: 'NOR',
  cortisol: 'COR',
  oxytocine: 'OXY',
  endorfine: 'END',
}

function HormoneBar({ label, value }: { label: string; value: number }) {
  const pct = Math.round(value * 100)
  const color =
    value >= 0.7 ? 'bg-success' : value >= 0.4 ? 'bg-warning' : 'bg-danger'
  return (
    <div className="flex items-center gap-2 text-xs">
      <span className="w-8 text-gray-500">{label}</span>
      <div className="flex-1 bg-surface-0 rounded-full h-2 overflow-hidden">
        <div className={`h-full ${color} transition-all`} style={{ width: `${pct}%` }} />
      </div>
      <span className="w-8 text-right text-gray-400">{value.toFixed(2)}</span>
    </div>
  )
}

export function DashboardPage({ ws }: { ws: WsProps }) {
  const { data, error, refetch } = useApi<StatusData>('/api/status')
  const [liveHormonal, setLiveHormonal] = useState<HormonalState | null>(null)

  useEffect(() => {
    const unsub = ws.subscribe('status', (d: unknown) => {
      const status = d as StatusData
      if (status.hormonal_live) {
        setLiveHormonal(status.hormonal_live)
      }
    })
    return unsub
  }, [ws])

  // Refresh elke 10s, maar alleen als we verbonden zijn
  useEffect(() => {
    if (!ws.connected) return
    const interval = setInterval(refetch, 10000)
    return () => clearInterval(interval)
  }, [refetch, ws.connected])

  if (error && !data) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-center">
        <div className="text-4xl mb-4 text-gray-600">--</div>
        <h2 className="text-lg font-bold text-gray-300 mb-2">Backend niet bereikbaar</h2>
        <p className="text-sm text-gray-500 max-w-md">
          Start CortexBot in serve mode om het dashboard te gebruiken:
        </p>
        <code className="mt-2 bg-surface-1 border border-surface-3 rounded px-3 py-1.5 text-sm text-accent">
          uv run python -m cortexbot serve
        </code>
        <button
          onClick={refetch}
          className="mt-4 text-xs text-gray-500 hover:text-gray-300 underline"
        >
          Opnieuw proberen
        </button>
      </div>
    )
  }

  if (!data) return <div className="text-gray-500">Laden...</div>

  const hormonal = liveHormonal || data.hormonal_live

  return (
    <div className="space-y-6">
      <h2 className="text-lg font-bold text-gray-200">Dashboard</h2>

      {/* Metrics grid */}
      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard label="Cycles vandaag" value={data.cycle_count_today} sub={`${data.cycle_success_today} ok`} />
        <MetricCard label="Tokens vandaag" value={data.daily_tokens.toLocaleString()} sub={`$${data.daily_cost.toFixed(4)}`} />
        <MetricCard label="Actieve sessies" value={data.session_count} />
        <MetricCard
          label="Errors (24h)"
          value={data.error_count_24h}
          variant={data.error_count_24h > 0 ? 'danger' : 'success'}
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        {/* Hormonal state */}
        <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Hormonaal Systeem</h3>
          {hormonal ? (
            <>
              <div className="flex items-center gap-2 mb-3">
                <StatusBadge variant="info">{hormonal.mood}</StatusBadge>
                {hormonal.inner_voice && (
                  <span className="text-xs text-gray-500 italic">"{hormonal.inner_voice}"</span>
                )}
              </div>
              <div className="space-y-1.5">
                {Object.entries(HORMONE_LABELS).map(([key, label]) => (
                  <HormoneBar
                    key={key}
                    label={label}
                    value={(hormonal as unknown as Record<string, number>)[key] ?? 0}
                  />
                ))}
              </div>
            </>
          ) : (
            <p className="text-sm text-gray-500">Niet beschikbaar</p>
          )}
        </div>

        {/* Memory */}
        <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Geheugen</h3>
          <div className="grid grid-cols-3 gap-3 text-center">
            <div>
              <div className="text-2xl font-bold text-warning">{data.memory_short}</div>
              <div className="text-xs text-gray-500">Short-term</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-success">{data.memory_long}</div>
              <div className="text-xs text-gray-500">Long-term</div>
            </div>
            <div>
              <div className="text-2xl font-bold text-gray-300">{data.memory_short + data.memory_long}</div>
              <div className="text-xs text-gray-500">Totaal</div>
            </div>
          </div>
        </div>

        {/* Agents */}
        <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Agents</h3>
          {Object.entries(data.agents_config).length > 0 ? (
            <div className="space-y-2">
              {Object.entries(data.agents_config).map(([name, config]) => {
                const cfg = config as Record<string, string>
                return (
                  <div key={name} className="flex items-center justify-between text-xs">
                    <span className="font-medium text-gray-200">{name}</span>
                    <div className="flex gap-2">
                      <StatusBadge
                        variant={cfg.trust_level === 'owner' ? 'success' : cfg.trust_level === 'trusted' ? 'warning' : 'error'}
                      >
                        {cfg.trust_level}
                      </StatusBadge>
                      <span className="text-gray-500">{cfg.permission_level}</span>
                    </div>
                  </div>
                )
              })}
            </div>
          ) : (
            <p className="text-sm text-gray-500">Geen agents geconfigureerd</p>
          )}
        </div>

        {/* Recente cycles */}
        <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Recente Cycles</h3>
          <div className="space-y-1.5">
            {data.recent_cycles.slice(0, 6).map((cycle) => (
              <div key={cycle.id} className="flex items-center gap-2 text-xs">
                <StatusBadge variant={cycle.success ? 'success' : 'error'}>
                  {cycle.success ? 'OK' : 'FAIL'}
                </StatusBadge>
                <span className="flex-1 truncate text-gray-300">
                  {cycle.task_description || '-'}
                </span>
                <span className="text-gray-500">{cycle.tier}</span>
                <span className="text-gray-500">{cycle.tokens_used.toLocaleString()}t</span>
              </div>
            ))}
            {data.recent_cycles.length === 0 && (
              <p className="text-sm text-gray-500">Geen recente cycles</p>
            )}
          </div>
        </div>
      </div>

      {/* Model/tier breakdown */}
      {Object.keys(data.model_tokens ?? {}).length > 0 && (
        <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
          <h3 className="text-sm font-semibold text-gray-300 mb-3">Token Verdeling</h3>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-gray-500 border-b border-surface-3">
                <th className="text-left pb-2 font-medium">Model</th>
                <th className="text-right pb-2 font-medium">Tokens</th>
                <th className="text-right pb-2 font-medium">Kosten</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(data.model_tokens ?? {})
                .sort(([, a], [, b]) => b - a)
                .map(([mdl, tokens]) => {
                  const cost = (data.model_cost ?? {})[mdl] ?? 0
                  const shortName = mdl.includes('/') ? mdl.split('/').slice(-1)[0] : mdl
                  return (
                    <tr key={mdl} className="border-b border-surface-3/50 last:border-0">
                      <td className="py-1.5 text-gray-300" title={mdl}>{shortName}</td>
                      <td className="py-1.5 text-right text-gray-200">{tokens.toLocaleString()}</td>
                      <td className="py-1.5 text-right text-gray-400">${cost.toFixed(4)}</td>
                    </tr>
                  )
                })}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

function MetricCard({
  label,
  value,
  sub,
  variant = 'info',
}: {
  label: string
  value: number | string
  sub?: string
  variant?: string
}) {
  return (
    <div className="bg-surface-1 rounded-lg p-4 border border-surface-3">
      <div className="text-xs text-gray-500 mb-1">{label}</div>
      <div
        className={`text-2xl font-bold ${
          variant === 'danger' ? 'text-danger' : variant === 'success' ? 'text-success' : 'text-gray-200'
        }`}
      >
        {value}
      </div>
      {sub && <div className="text-xs text-gray-500 mt-0.5">{sub}</div>}
    </div>
  )
}
