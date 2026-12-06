import type { ReactNode } from 'react'
import { Grid, List, Table, type TableProps } from 'antd'


interface Props<T extends object> {
  data: T[]
  columns: TableProps<T>['columns']
  rowKey: string | ((record: T) => string)
  renderMobile: (record: T) => ReactNode
  loading?: boolean
  scrollX?: number | true | 'max-content'
  pageSize?: number
}


export function ResponsiveDataView<T extends object>({
  data,
  columns,
  rowKey,
  renderMobile,
  loading,
  scrollX,
  pageSize = 20,
}: Props<T>) {
  const screens = Grid.useBreakpoint()
  if (screens.md) {
    return (
      <Table<T>
        size="small"
        className="workspace-table"
        rowKey={rowKey}
        columns={columns}
        dataSource={data}
        loading={loading}
        scroll={scrollX ? { x: scrollX } : undefined}
        pagination={{ hideOnSinglePage: true, pageSize, showSizeChanger: false }}
      />
    )
  }
  const keyFor = (record: T) => typeof rowKey === 'function' ? rowKey(record) : String(record[rowKey as keyof T])
  return (
    <List
      className="workspace-mobile-list"
      loading={loading}
      dataSource={data}
      renderItem={(item) => <List.Item key={keyFor(item)}>{renderMobile(item)}</List.Item>}
    />
  )
}
