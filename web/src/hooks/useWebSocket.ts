import { useCallback, useEffect, useRef, useState } from 'react'
import type { WsFrame } from '../types/ws'

type Listener = (data: unknown) => void

// Exponential backoff: 2s, 4s, 8s, 16s, max 30s
const BASE_DELAY = 2000
const MAX_DELAY = 30000

export function useWebSocket() {
  const wsRef = useRef<WebSocket | null>(null)
  const listenersRef = useRef(new Map<string, Set<Listener>>())
  const [connected, setConnected] = useState(false)
  const reconnectTimer = useRef<ReturnType<typeof setTimeout>>(undefined)
  const retryCount = useRef(0)
  const mountedRef = useRef(true)

  const connect = useCallback(() => {
    if (!mountedRef.current) return
    if (wsRef.current?.readyState === WebSocket.OPEN) return
    // Sluit bestaande connectie als die nog in CONNECTING state zit
    if (wsRef.current?.readyState === WebSocket.CONNECTING) return

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
    let ws: WebSocket
    try {
      ws = new WebSocket(`${protocol}//${window.location.host}/ws`)
    } catch {
      // Browser kan WebSocket weigeren bij herhaalde failures
      scheduleReconnect()
      return
    }

    ws.onopen = () => {
      if (!mountedRef.current) { ws.close(); return }
      setConnected(true)
      retryCount.current = 0
    }

    ws.onclose = () => {
      if (!mountedRef.current) return
      setConnected(false)
      wsRef.current = null
      scheduleReconnect()
    }

    ws.onerror = () => {
      // onclose wordt automatisch na onerror aangeroepen
    }

    ws.onmessage = (event) => {
      try {
        const frame: WsFrame = JSON.parse(event.data)
        const listeners = listenersRef.current.get(frame.channel)
        if (listeners) {
          for (const listener of listeners) {
            listener(frame.data)
          }
        }
      } catch {
        // Ignore parse errors
      }
    }

    wsRef.current = ws
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  const scheduleReconnect = useCallback(() => {
    if (!mountedRef.current) return
    if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
    const delay = Math.min(BASE_DELAY * Math.pow(2, retryCount.current), MAX_DELAY)
    retryCount.current++
    reconnectTimer.current = setTimeout(connect, delay)
  }, [connect])

  useEffect(() => {
    mountedRef.current = true
    connect()
    return () => {
      mountedRef.current = false
      if (reconnectTimer.current) clearTimeout(reconnectTimer.current)
      if (wsRef.current) {
        wsRef.current.onclose = null  // Voorkom reconnect bij cleanup
        wsRef.current.close()
        wsRef.current = null
      }
    }
  }, [connect])

  const subscribe = useCallback((channel: string, listener: Listener) => {
    if (!listenersRef.current.has(channel)) {
      listenersRef.current.set(channel, new Set())
    }
    listenersRef.current.get(channel)!.add(listener)

    return () => {
      listenersRef.current.get(channel)?.delete(listener)
    }
  }, [])

  const send = useCallback((data: Record<string, unknown>) => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(data))
    }
  }, [])

  return { connected, subscribe, send }
}
