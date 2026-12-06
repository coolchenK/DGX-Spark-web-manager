import { useQuery } from '@tanstack/react-query'
import { Input, Tag, Typography } from 'antd'
import { useMemo, useState } from 'react'

import { api } from '../api/client'
import type { AuditEvent } from '../api/types'
import { PageHeader } from '../components/PageHeader'
import { QueryState } from '../components/QueryState'
import { ResponsiveDataView } from '../components/ResponsiveDataView'
import { StatusBadge } from '../components/StatusBadge'
import { formatDate } from '../utils/format'


export function AuditPage() {
  const [filter, setFilter] = useState('')
  const events = useQuery({ queryKey: ['audit'], queryFn: () => api.get<AuditEvent[]>('/api/audit?limit=500'), refetchInterval: 10_000 })
  const data = useMemo(() => (events.data ?? []).filter((item) => `${item.action} ${item.actor} ${item.resource_type}`.toLowerCase().includes(filter.toLowerCase())), [events.data, filter])
  return (
    <div className="page-stack">
      <PageHeader
        title="日志与审计"
        meta={events.data ? `${data.length} 条记录` : undefined}
        extra={(
          <Input.Search
            className="workspace-toolbar-search"
            allowClear
            placeholder="筛选动作、用户或资源"
            value={filter}
            onChange={(event) => setFilter(event.target.value)}
          />
        )}
      />
      <QueryState loading={events.isLoading} error={events.error} empty={!data.length}>
        <div className="workspace-surface">
          <ResponsiveDataView
            data={data}
            rowKey="id"
            columns={[
              { title: '时间', dataIndex: 'created_at', width: 168, render: (value) => <span className="tabular-num">{formatDate(value)}</span> },
              { title: '动作', dataIndex: 'action', render: (value) => <Typography.Text code>{value}</Typography.Text> },
              { title: '资源', render: (_, item) => <div className="primary-cell"><strong>{item.resource_type}</strong><small>{item.resource_id ?? 'system'}</small></div> },
              { title: '用户', dataIndex: 'actor', width: 104 },
              { title: '来源 IP', dataIndex: 'source_ip', width: 132, render: (value) => <span className="mono-text">{value ?? '本机'}</span> },
              { title: '结果', dataIndex: 'outcome', width: 104, render: (value) => <StatusBadge status={value} /> },
            ]}
            renderMobile={(item) => (
              <div className="mobile-record">
                <div><Typography.Text code>{item.action}</Typography.Text> <StatusBadge status={item.outcome} /></div>
                <Typography.Text type="secondary">{item.resource_type} · {item.resource_id ?? 'system'}</Typography.Text>
                <Tag bordered={false} className="meta-pill">{item.actor}</Tag>
                <small className="tabular-num">{formatDate(item.created_at)}</small>
              </div>
            )}
          />
        </div>
      </QueryState>
    </div>
  )
}
