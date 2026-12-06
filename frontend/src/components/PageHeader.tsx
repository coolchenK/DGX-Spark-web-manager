import type { ReactNode } from 'react'
import { Space, Typography } from 'antd'


export function PageHeader({
  title,
  description,
  meta,
  extra,
}: {
  title: string
  description?: string
  meta?: ReactNode
  extra?: ReactNode
}) {
  return (
    <header className="page-header">
      <div className="page-header-main">
        <div className="page-header-title-row">
          <Typography.Title level={1}>{title}</Typography.Title>
          {meta && <div className="page-header-meta">{meta}</div>}
        </div>
        {description && <Typography.Paragraph type="secondary">{description}</Typography.Paragraph>}
      </div>
      {extra && <Space wrap size={8} className="page-header-extra">{extra}</Space>}
    </header>
  )
}
