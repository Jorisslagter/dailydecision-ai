export interface Session {
  id: string
  started_at: string
  last_active: string
  source: string
  user_id: string | null
  message_count: number
  token_count: number
  status: string
}

export interface ConversationMessage {
  id: number
  session_id: string
  role: 'user' | 'assistant' | 'tool' | 'summary'
  content: string
  tool_calls: string | null
  tool_call_id: string | null
  token_count: number
  created_at: string
}

export interface Cycle {
  id: string
  task_description: string
  strategy: string
  tier: string
  risk_level: string
  tokens_used: number
  iterations: number
  success: number
  started_at: string
  duration_ms: number
}

export interface Memory {
  id: string
  content: string
  layer: string
  importance: number
  access_count: number
  created_at: string
  last_accessed: string
}

export interface HormonalState {
  mood: string
  dopamine: number
  serotonine: number
  noradrenaline: number
  cortisol: number
  oxytocine: number
  endorfine: number
  inner_voice?: string
}

export interface CbsFlowStep {
  id: string
  prompt_injection: string
  terminal: boolean
  transitions: { goto: string; when: Record<string, string>; set: Record<string, string> }[]
  actions: { type: string; event?: string; flow_id?: string }[]
}

export interface CbsFlow {
  id: string
  name: string
  description: string
  trigger: {
    singleton: boolean
    conditions: { type: string; value: string }[]
  }
  steps: CbsFlowStep[]
}

export interface CbsActiveFlow {
  instance_id: string
  session_id: string
  flow_id: string
  flow_name: string
  current_step: string
  step_turns: number
  total_turns: number
  variables: Record<string, unknown>
  started_at: string | null
}

export interface TableInfo {
  name: string
  count: number
}

export interface QueryResult {
  rows: Record<string, unknown>[]
  count: number
  elapsed_ms: number
}

export interface Connection {
  id: string
  adapter_type: string
  agent: string
  enabled: boolean
  scope: string
  interrupt_policy: string
  permissions: { read: boolean; write: boolean; trigger: boolean; signal: boolean }
  settings: Record<string, unknown>
}

export interface MeshPeer {
  id: string
  tailscale_hostname: string
  api_port: number
  status: 'online' | 'offline' | 'unknown'
  last_seen?: string
  version?: string
  capabilities?: { hardware: string[]; services: string[]; tags: string[] }
}

export interface MeshNodeConfig {
  id: string
  name: string
  role: string
  api_port: number
  capabilities: { hardware: string[]; services: string[]; tags: string[] }
}

export interface StatusData {
  cycle_count_today: number
  cycle_success_today: number
  daily_tokens: number
  daily_cost: number
  session_count: number
  memory_short: number
  memory_long: number
  error_count_24h: number
  hormonal_live: HormonalState | null
  agents_config: Record<string, unknown>
  recent_cycles: Cycle[]
  active_sessions: Session[]
  tier_tokens: Record<string, number>
  model_tokens: Record<string, number>
  model_cost: Record<string, number>
  [key: string]: unknown
}
