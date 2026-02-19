import { NavLink } from 'react-router-dom'

const links = [
  { to: '/', label: 'Dashboard', icon: '~' },
  { to: '/debug', label: 'Debug', icon: '>' },
  { to: '/sessions', label: 'Sessions', icon: '#' },
  { to: '/cbs', label: 'CBS Flows', icon: '%' },
  { to: '/database', label: 'Database', icon: '@' },
  { to: '/connectors', label: 'Connectors', icon: '&' },
  { to: '/nodes', label: 'Nodes', icon: '*' },
]

export function Sidebar({ connected }: { connected: boolean }) {
  return (
    <aside className="w-52 bg-surface-1 border-r border-surface-3 flex flex-col h-screen sticky top-0">
      <div className="p-4 border-b border-surface-3">
        <h1 className="text-sm font-bold text-accent">CortexBot</h1>
        <div className="flex items-center gap-1.5 mt-1">
          <span
            className={`w-2 h-2 rounded-full ${connected ? 'bg-success' : 'bg-danger'}`}
          />
          <span className="text-xs text-gray-500">
            {connected ? 'verbonden' : 'verbinden...'}
          </span>
        </div>
      </div>
      <nav className="flex-1 p-2">
        {links.map((link) => (
          <NavLink
            key={link.to}
            to={link.to}
            end={link.to === '/'}
            className={({ isActive }) =>
              `flex items-center gap-2 px-3 py-2 rounded text-sm transition-colors ${
                isActive
                  ? 'bg-accent/15 text-accent'
                  : 'text-gray-400 hover:text-gray-200 hover:bg-surface-2'
              }`
            }
          >
            <span className="w-4 text-center opacity-60">{link.icon}</span>
            {link.label}
          </NavLink>
        ))}
      </nav>
    </aside>
  )
}
