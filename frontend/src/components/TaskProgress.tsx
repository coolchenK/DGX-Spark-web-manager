import { Alert, Button, Flex, Progress, Space, Typography } from 'antd'
import { FileTextOutlined, PauseOutlined, PlayCircleOutlined, StopOutlined } from '@ant-design/icons'

import type { TaskRecord } from '../api/types'
import { formatBytes, formatDate } from '../utils/format'
import { StatusBadge } from './StatusBadge'

const taskTypeLabels: Record<string, string> = {
  download: '模型下载',
  benchmark: '性能测速',
  deployment: '服务部署',
  'deployment.create': '创建部署',
  'deployment.update': '更新部署',
  'deployment.start': '启动实例',
  'deployment.stop': '停止实例',
  'deployment.restart': '重启实例',
  'deployment.delete': '卸载服务',
  delete: '清理删除',
  image_generation: '图片生成',
  ops: 'AI 运维',
}


export function TaskProgress({
  task,
  onPause,
  onResume,
  onCancel,
  onViewLogs,
  busy,
}: {
  task: TaskRecord
  onPause?: () => void
  onResume?: () => void
  onCancel?: () => void
  onViewLogs?: () => void
  busy?: boolean
}) {
  const canPause = ['queued', 'running'].includes(task.status)
  const canResume = ['paused', 'failed', 'cancelled'].includes(task.status)
  const canCancel = ['queued', 'running', 'paused'].includes(task.status)
  return (
    <article className="task-progress">
      <Flex justify="space-between" align="flex-start" gap={12} wrap>
        <div className="primary-cell"><Space><StatusBadge status={task.status} /><strong>{task.title}</strong></Space><small>{taskTypeLabels[task.type] ?? task.type} · {formatDate(task.updated_at)}</small></div>
        <Space size={4}>
          {onViewLogs && <Button size="small" type="text" icon={<FileTextOutlined />} aria-label={`查看日志 ${task.title}`} onClick={onViewLogs}>日志</Button>}
          {canPause && onPause && <Button size="small" icon={<PauseOutlined />} aria-label="暂停任务" loading={busy} onClick={onPause} />}
          {canResume && onResume && <Button size="small" icon={<PlayCircleOutlined />} aria-label="继续任务" loading={busy} onClick={onResume} />}
          {canCancel && onCancel && <Button size="small" danger icon={<StopOutlined />} aria-label="取消任务" loading={busy} onClick={onCancel} />}
        </Space>
      </Flex>
      <Progress
        percent={Math.round(task.progress)}
        size={['100%', 5]}
        status={task.status === 'failed' ? 'exception' : task.status === 'succeeded' ? 'success' : 'active'}
        strokeColor={task.status === 'failed' ? 'var(--color-error)' : task.status === 'succeeded' ? 'var(--color-success)' : 'var(--color-info)'}
        trailColor="var(--color-track)"
      />
      {task.total_bytes != null && <Typography.Text type="secondary">{formatBytes(task.completed_bytes)} / {formatBytes(task.total_bytes)}{task.speed_bytes_per_second ? ` · ${formatBytes(task.speed_bytes_per_second)}/s` : ''}{task.eta_seconds != null ? ` · 剩余约 ${Math.max(1, Math.ceil(task.eta_seconds / 60))} 分钟` : ''}</Typography.Text>}
      {task.error && <Alert type="error" showIcon message={task.error} />}
    </article>
  )
}
