import { useState } from 'react'

export function JsonViewer({ data, maxHeight = '300px' }: { data: unknown; maxHeight?: string }) {
  const [expanded, setExpanded] = useState(false)
  const text = JSON.stringify(data, null, 2)
  const isLong = text.length > 500

  return (
    <div className="relative">
      <pre
        className="bg-surface-0 rounded p-3 text-xs text-gray-400 overflow-auto"
        style={{ maxHeight: expanded ? 'none' : maxHeight }}
      >
        {text}
      </pre>
      {isLong && !expanded && (
        <button
          onClick={() => setExpanded(true)}
          className="absolute bottom-2 right-2 text-xs text-accent hover:underline bg-surface-0 px-2 py-1 rounded"
        >
          expand
        </button>
      )}
    </div>
  )
}
