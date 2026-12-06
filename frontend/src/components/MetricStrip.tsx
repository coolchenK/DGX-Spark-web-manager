import type { ReactNode } from 'react'
import { Progress, Tooltip } from 'antd'


interface Metric {
  label: string
  value: string
  detail?: string
  percent?: number | null
  icon: ReactNode
}


function strokeFor(percent: number): string {
  if (percent >= 90) return 'var(--color-error)'
  if (percent >= 75) return 'var(--color-warning)'
  return 'var(--color-primary)'
}

export function MetricStrip({ metrics }: { metrics: Metric[] }) {
  return (
    <section className="metric-strip" aria-label="资源指标">
      {metrics.map((metric) => (
        <div className="metric-item" key={metric.label}>
          <div className="metric-head">
            <span className="metric-label">{metric.label}</span>
            <span className="metric-icon" aria-hidden="true">{metric.icon}</span>
          </div>
          <div className="metric-copy">
            <strong>{metric.value}</strong>
            {metric.detail && <Tooltip title={metric.detail}><small>{metric.detail}</small></Tooltip>}
          </div>
          {metric.percent != null && (
            <Progress
              percent={Math.round(metric.percent)}
              size={['100%', 4]}
              showInfo={false}
              strokeColor={strokeFor(metric.percent)}
              trailColor="var(--color-track)"
            />
          )}
        </div>
      ))}
    </section>
  )
}
