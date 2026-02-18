const colors: Record<string, string> = {
  success: 'bg-success/20 text-success',
  error: 'bg-danger/20 text-danger',
  warning: 'bg-warning/20 text-warning',
  info: 'bg-accent/20 text-accent',
  active: 'bg-success/20 text-success',
  inactive: 'bg-gray-600/20 text-gray-500',
}

export function StatusBadge({
  variant = 'info',
  children,
}: {
  variant?: keyof typeof colors
  children: React.ReactNode
}) {
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded text-xs font-medium ${
        colors[variant] || colors.info
      }`}
    >
      {children}
    </span>
  )
}
