export type WsChannel = 'debug' | 'tokens' | 'thinking' | 'task' | 'tool' | 'agent' | 'status' | 'web_chat'

export interface WsFrame<T = unknown> {
  channel: WsChannel
  data: T
  ts: number
}

export interface DebugEvent {
  module: string
  message: string
  elapsed_ms: number | null
}

export interface TokenEvent {
  token: string
}

export interface ThinkingEvent {
  label: string | null
}

export interface TaskEvent {
  source: string
  description: string
}

export interface ToolEvent {
  name: string
  arguments: Record<string, unknown>
  result: string
}

export interface AgentEvent {
  agent: string
  trust: string
  mode: string
  session_id: string | null
}
