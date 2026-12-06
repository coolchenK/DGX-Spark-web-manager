import { ApiOutlined, ArrowRightOutlined, DatabaseOutlined, HddOutlined, PlusOutlined, ReloadOutlined, ThunderboltOutlined } from '@ant-design/icons'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { Button, Flex, List, Tag, Typography, message } from 'antd'
import { useNavigate } from 'react-router-dom'

import { api } from '../api/client'
import type { Deployment, GatewayStats, OperationPlan, SystemSnapshot, TaskRecord } from '../api/types'
import { MetricStrip } from '../components/MetricStrip'
import { PageHeader } from '../components/PageHeader'
import { QueryState } from '../components/QueryState'
import { ResponsiveDataView } from '../components/ResponsiveDataView'
import { StatusBadge } from '../components/StatusBadge'
import { formatBytes, formatDate, formatDuration, percent } from '../utils/format'


export function DashboardPage() {
  const queryClient = useQueryClient()
  const navigate = useNavigate()
  const system = useQuery({ queryKey: ['system'], queryFn: () => api.get<SystemSnapshot>('/api/system'), refetchInterval: 15_000 })
  const deployments = useQuery({ queryKey: ['deployments'], queryFn: () => api.get<Deployment[]>('/api/deployments'), refetchInterval: 10_000 })
  const tasks = useQuery({ queryKey: ['tasks', 6], queryFn: () => api.get<TaskRecord[]>('/api/tasks?limit=6'), refetchInterval: 3_000 })
  const stats = useQuery({ queryKey: ['gateway-stats'], queryFn: () => api.get<GatewayStats>('/api/gateway/stats'), refetchInterval: 15_000 })
  const diagnostics = useQuery({ queryKey: ['diagnostics'], queryFn: () => api.get<OperationPlan[]>('/api/diagnostics'), refetchInterval: 15_000 })
  const scan = useMutation({
    mutationFn: () => api.post<{ models: number; deployments: number }>('/api/discovery/scan'),
    onSuccess: (result) => {
      message.success(`发现 ${result.models} 个模型和 ${result.deployments} 个部署`)
      queryClient.invalidateQueries()
    },
  })

  const snapshot = system.data
  const gpu = snapshot?.gpus[0]
  const runningDeployments = (deployments.data ?? []).filter((deployment) => deployment.status === 'running')
  const failedTasks = (tasks.data ?? []).filter((task) => task.status === 'failed').slice(0, 2)
  const activePlans = (diagnostics.data ?? []).slice(0, 2)
  const hasAlerts = failedTasks.length > 0 || activePlans.length > 0
  const metrics = snapshot ? [
    { label: 'CPU', value: `${snapshot.cpu.percent.toFixed(0)}%`, detail: `${snapshot.cpu.cores} 核心`, percent: snapshot.cpu.percent, icon: <ThunderboltOutlined /> },
    { label: '统一内存', value: formatBytes(snapshot.memory.used_bytes), detail: `共 ${formatBytes(snapshot.memory.total_bytes)}`, percent: percent(snapshot.memory.used_bytes, snapshot.memory.total_bytes), icon: <DatabaseOutlined /> },
    { label: '系统磁盘', value: formatBytes(snapshot.disk.used_bytes), detail: `共 ${formatBytes(snapshot.disk.total_bytes)}`, percent: percent(snapshot.disk.used_bytes, snapshot.disk.total_bytes), icon: <HddOutlined /> },
    { label: 'GPU', value: gpu ? (gpu.utilization_percent == null ? '不支持' : `${gpu.utilization_percent}%`) : '未检测到', detail: gpu?.name ?? 'NVIDIA GPU', percent: gpu?.utilization_percent, icon: <ApiOutlined /> },
  ] : []

  return (
    <div className="page-stack">
      <PageHeader
        title="系统概览"
        extra={(
          <>
            <Button icon={<ReloadOutlined />} loading={scan.isPending} onClick={() => scan.mutate()}>重新发现</Button>
            <Button type="primary" icon={<PlusOutlined />} onClick={() => navigate('/deployments?create=1')}>新建部署</Button>
          </>
        )}
      />
      <QueryState loading={system.isLoading} error={system.error} onRetry={() => system.refetch()}>
        {snapshot && (
          <>
            <section className="device-strip" aria-label="设备状态">
              <div className="device-strip-host">
                <span className="device-strip-host-id">
                  <span className="online-pulse" aria-hidden="true" />
                  <strong>{snapshot.hostname}</strong>
                </span>
                <span className="device-strip-mobile-summary">
                  {snapshot.architecture} · {gpu?.temperature_c != null ? `${gpu.temperature_c}°C` : '—'} · {gpu?.power_w != null ? `${gpu.power_w}W` : '—'} · {formatDuration(snapshot.uptime_seconds)}
                </span>
              </div>
              <dl>
                <div><dt>架构</dt><dd>{snapshot.architecture}</dd></div>
                <div><dt>系统</dt><dd>{snapshot.os}</dd></div>
                <div><dt>驱动</dt><dd>{gpu?.driver_version ?? '未检测到'}</dd></div>
                <div><dt>温度</dt><dd>{gpu ? (gpu.temperature_c == null ? '不支持' : `${gpu.temperature_c} °C`) : '未检测到'}</dd></div>
                <div><dt>功耗</dt><dd>{gpu ? (gpu.power_w == null ? '不支持' : `${gpu.power_w} W`) : '未检测到'}</dd></div>
                <div><dt>运行时间</dt><dd>{formatDuration(snapshot.uptime_seconds)}</dd></div>
              </dl>
            </section>
            <MetricStrip metrics={metrics} />
          </>
        )}
      </QueryState>

      <section className="traffic-band" aria-label="网关实时流量">
        <div><span>近 1 分钟请求</span><strong>{stats.data?.requests_last_minute ?? 0}</strong></div>
        <div><span>当前并发</span><strong>{stats.data?.active_requests ?? 0}</strong></div>
        <div><span>错误率</span><strong>{((stats.data?.error_rate ?? 0) * 100).toFixed(1)}%</strong></div>
        <div><span>Token 吞吐（{Math.round((stats.data?.throughput_window_seconds ?? 300) / 60)} 分钟）</span><strong>{stats.data?.tokens_per_second ?? 0}/s</strong></div>
      </section>

      <section className="dashboard-grid">
        <div className="workspace-surface deployment-section">
          <div className="section-heading">
            <div className="section-heading-copy">
              <h2>推理服务</h2>
              <p>{runningDeployments.length} 个运行中</p>
            </div>
            <Button type="text" size="small" iconPosition="end" icon={<ArrowRightOutlined />} onClick={() => navigate('/deployments')}>
              全部部署
            </Button>
          </div>
          <QueryState loading={deployments.isLoading} error={deployments.error} empty={!runningDeployments.length}>
            <ResponsiveDataView
              data={runningDeployments}
              rowKey="id"
              columns={[
                {
                  title: '实例',
                  dataIndex: 'name',
                  render: (_, item) => (
                    <div className="primary-cell">
                      <button type="button" className="row-link-btn" onClick={() => navigate(`/deployments?deployment=${item.id}`)}>
                        {item.name}
                      </button>
                      <small>{item.api_model_name}</small>
                    </div>
                  ),
                },
                { title: '运行时', dataIndex: 'runtime', width: 92, render: (value) => <Tag bordered={false} className="meta-pill">{value}</Tag> },
                { title: '端点', dataIndex: 'endpoint_url', width: 160, responsive: ['lg'], render: (value: string) => <span className="mono-text">{value.replace(/^https?:\/\//, '')}</span> },
                { title: '状态', dataIndex: 'health', width: 108, render: (value) => <StatusBadge status={value} /> },
              ]}
              renderMobile={(item) => (
                <div className="mobile-record">
                  <Flex justify="space-between" align="center" gap={8}>
                    <button type="button" className="row-link-btn" onClick={() => navigate(`/deployments?deployment=${item.id}`)}>{item.name}</button>
                    <StatusBadge status={item.health} />
                  </Flex>
                  <Typography.Text type="secondary">{item.api_model_name}</Typography.Text>
                  <dl><div><dt>运行时</dt><dd>{item.runtime}</dd></div><div><dt>端点</dt><dd>{item.endpoint_url.replace(/^https?:\/\//, '')}</dd></div></dl>
                </div>
              )}
            />
          </QueryState>
        </div>

        <div className="dashboard-rail">
          {hasAlerts && (
            <section className="workspace-section" aria-label="告警与待审批">
              <div className="section-heading">
                <div className="section-heading-copy">
                  <h2>告警与诊断</h2>
                  <p>{failedTasks.length + activePlans.length} 项待关注</p>
                </div>
                <Button type="text" size="small" iconPosition="end" icon={<ArrowRightOutlined />} onClick={() => navigate('/diagnostics')}>
                  前往运维
                </Button>
              </div>
              <div className="dashboard-alert-list">
                {activePlans.map((plan) => (
                  <button
                    key={plan.id}
                    type="button"
                    className={`dashboard-alert-item ${plan.status === 'pending' ? '' : 'is-info'}`}
                    onClick={() => navigate(`/diagnostics?plan=${encodeURIComponent(plan.id)}${plan.deployment_id ? `&deployment=${encodeURIComponent(plan.deployment_id)}` : ''}`)}
                  >
                    <div className="dashboard-alert-head">
                      <strong>{plan.summary}</strong>
                      <StatusBadge status={plan.status} />
                    </div>
                    <div className="dashboard-alert-foot">
                      <small>{plan.diagnosis}</small>
                      <span className="dashboard-alert-cta">处理 <ArrowRightOutlined /></span>
                    </div>
                  </button>
                ))}
                {failedTasks.map((task) => (
                  <button
                    key={task.id}
                    type="button"
                    className="dashboard-alert-item is-error"
                    onClick={() => navigate(`/tasks?task=${encodeURIComponent(task.id)}`)}
                  >
                    <div className="dashboard-alert-head">
                      <strong>{task.title}</strong>
                      <StatusBadge status={task.status} />
                    </div>
                    <div className="dashboard-alert-foot">
                      <small>{task.error ?? '任务执行失败'}</small>
                      <span className="dashboard-alert-cta">日志 <ArrowRightOutlined /></span>
                    </div>
                  </button>
                ))}
              </div>
            </section>
          )}

          <div className="workspace-surface activity-section">
            <div className="section-heading">
              <div className="section-heading-copy">
                <h2>最近任务</h2>
              </div>
              <Button type="text" size="small" iconPosition="end" icon={<ArrowRightOutlined />} onClick={() => navigate('/tasks')}>
                全部任务
              </Button>
            </div>
            <QueryState loading={tasks.isLoading} error={tasks.error} empty={!tasks.data?.length}>
              <List
                dataSource={tasks.data}
                renderItem={(task) => (
                  <List.Item>
                    <button type="button" className="task-summary-btn" onClick={() => navigate(`/tasks?task=${encodeURIComponent(task.id)}`)}>
                      <div className="task-summary-title">
                        <StatusBadge status={task.status} />
                        <strong>{task.title}</strong>
                      </div>
                      <span className="task-summary-time">{formatDate(task.updated_at)}</span>
                    </button>
                  </List.Item>
                )}
              />
            </QueryState>
          </div>
        </div>
      </section>
    </div>
  )
}
