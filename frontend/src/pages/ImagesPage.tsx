import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { InfoCircleOutlined } from '@ant-design/icons'
import { Alert, Button, Empty, Form, Image, Input, InputNumber, Popconfirm, Progress, Segmented, Select, Space, Tag, Tooltip, Typography, Upload } from 'antd'
import { useEffect, useState } from 'react'
import { api } from '../api/client'
import type { Deployment, TaskRecord } from '../api/types'
import { imageSharePrefix } from '../api/imageShare'
import { PageHeader } from '../components/PageHeader'

interface Parameters {
  prompt: string; steps: number; resolution: number; aspect_ratio: string
  width: number; height: number; seed: number | null
  operation?: 'generate'
}
interface ImageTask extends TaskRecord { request: Parameters; deployment_id: string; source_task_id?: string }
interface ReferenceImage { uid: string; name: string; data: string; width: number; height: number }

const defaults: Parameters = { prompt: '', steps: 2, resolution: 1024, aspect_ratio: 'auto', width: 1024, height: 1024, seed: null }
const active = (task: TaskRecord) => ['queued', 'running'].includes(task.status)
const labels: Record<string, string> = { queued: '排队中', running: '生成中', succeeded: '已完成', failed: '失败', cancelled: '已取消', paused: '已暂停' }

type ImageModel = Pick<Deployment, 'id' | 'name' | 'runtime' | 'status' | 'image_studio'>
type ImageClient = Pick<typeof api, 'get' | 'post' | 'delete'>

export function ImagesPage({ shareClient }: { shareClient?: ImageClient } = {}) {
  const shared = !!shareClient
  const client = shareClient ?? api
  const base = shared ? imageSharePrefix : '/api'
  const imageKey = shared ? ['image-share', 'images'] : ['images']
  const modelKey = shared ? ['image-share', 'models'] : ['deployments']
  const [copied, setCopied] = useState(false)
  const shareUrl = new URL(import.meta.env.VITE_IMAGE_SHARE_URL || '/image-studio', window.location.origin).href
  const [form] = Form.useForm<Parameters>()
  const [selected, setSelected] = useState<string>()
  const [focused, setFocused] = useState<string>()
  const [mode, setMode] = useState('text')
  const [references, setReferences] = useState<ReferenceImage[]>([])
  const [uploadError, setUploadError] = useState<string>()
  const [uploading, setUploading] = useState(false)
  const [switchTaskId, setSwitchTaskId] = useState<string>()
  const ratio = Form.useWatch('aspect_ratio', form)
  const resolution = Form.useWatch('resolution', form) ?? defaults.resolution
  const customWidth = Form.useWatch('width', form) ?? defaults.width
  const customHeight = Form.useWatch('height', form) ?? defaults.height
  const [ratioWidth, ratioHeight] = (ratio && ratio !== 'auto' && ratio !== 'custom' ? ratio : '1:1').split(':').map(Number)
  const referenceAspect = mode === 'edit' && references[0] ? references[0].width / references[0].height : 1
  const aspect = Math.min(16 / 9, Math.max(9 / 16, ratio === 'auto' ? referenceAspect : ratioWidth / ratioHeight))
  const dimensions = ratio === 'custom'
    ? [customWidth, customHeight]
    : [Math.round(resolution * Math.sqrt(aspect) / 32) * 32, Math.round(resolution / Math.sqrt(aspect) / 32) * 32]
  const cache = useQueryClient()
  const deployments = useQuery({ queryKey: modelKey, queryFn: () => client.get<ImageModel[]>(shared ? `${base}/models` : '/api/deployments'), refetchInterval: 5000 })
  const history = useQuery({ queryKey: imageKey, queryFn: () => client.get<ImageTask[]>(`${base}/images`), refetchInterval: 2000 })
  const models = (deployments.data ?? []).filter(d => d.runtime === 'viggle')
  const model = models.find(d => d.id === selected) ?? models.find(d => d.status === 'running') ?? models[0]
  const profile = model?.image_studio ?? { family: 'nitro', supports_edit: false, default_steps: 2, steps: [1, 2, 3, 4] }
  const isQwen = profile.family === 'qwen-turbo'
  const switchTask = useQuery({ queryKey: ['image-switch', switchTaskId], enabled: !!switchTaskId,
    queryFn: () => api.get<TaskRecord>(`/api/tasks/${switchTaskId}`),
    refetchInterval: query => query.state.data && !active(query.state.data) ? false : 1000 })
  const switching = !!switchTaskId && (!switchTask.data || active(switchTask.data))
  useEffect(() => {
    if (model && !selected) { setSelected(model.id); form.setFieldValue('steps', profile.default_steps) }
  }, [model, selected, form, profile.default_steps])
  useEffect(() => {
    if (switchTask.data && !active(switchTask.data)) void cache.invalidateQueries({ queryKey: ['deployments'] })
  }, [switchTask.data, cache])
  const items = history.data ?? []
  const current = items.find(t => t.id === focused) ?? items[0]
  const refresh = () => cache.invalidateQueries({ queryKey: imageKey })
  const generate = useMutation({
    mutationFn: (values: Parameters) => {
      if (mode === 'edit' && !references.length) throw new Error('请上传至少一张参考图')
      return client.post<ImageTask>(`${base}/images`, { ...values, seed: values.seed ?? null, deployment_id: model?.id, images: mode === 'edit' ? references.map(r => r.data) : [] })
    },
    onSuccess: task => { setFocused(task.id); void refresh() },
  })
  const action = useMutation({
    mutationFn: ({ id, operation }: { id: string; operation: 'cancel' | 'delete' | 'resume' }) => operation === 'delete' ? client.delete(`${base}/images/${id}`) : operation === 'resume' ? client.post(`${base}/tasks/${id}/resume`) : client.delete(`${base}/tasks/${id}`),
    onSuccess: refresh,
  })
  const start = useMutation({ mutationFn: () => api.post<TaskRecord>(`/api/images/models/${model?.id}/activate`), onSuccess: task => { setSwitchTaskId(task.id); void cache.invalidateQueries({ queryKey: ['deployments'] }) } })
  const error = generate.error ?? action.error ?? start.error ?? history.error ?? deployments.error
  const result = current?.status === 'succeeded' ? current.result : undefined

  function reuse(task: ImageTask) {
    if (models.some(d => d.id === task.deployment_id)) setSelected(task.deployment_id)
    setMode(Number(task.result.reference_count ?? 0) > 0 ? 'edit' : 'text'); setReferences([])
    form.setFieldsValue({ ...defaults, ...task.request, seed: typeof task.result.seed === 'number' ? task.result.seed : task.request.seed })
  }

  function selectModel(id: string) {
    setSelected(id); setMode('text'); setReferences([]); setUploadError(undefined)
    form.setFieldValue('steps', models.find(d => d.id === id)?.image_studio?.default_steps ?? 2)
    generate.reset()
  }

  async function addReference(file: File) {
    setUploadError(undefined)
    if (!['image/png', 'image/jpeg', 'image/webp'].includes(file.type) || file.size > 16 * 1024 * 1024) {
      setUploadError('请选择不超过 16 MiB 的 PNG、JPEG 或 WebP 图片'); return Upload.LIST_IGNORE
    }
    setUploading(true)
    try {
      const data = await new Promise<string>((resolve, reject) => {
        const reader = new FileReader(); reader.onload = () => resolve(String(reader.result)); reader.onerror = () => reject(new Error('读取图片失败')); reader.readAsDataURL(file)
      })
      const size = await new Promise<{ width: number; height: number }>((resolve, reject) => {
        const image = new window.Image(); image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight }); image.onerror = () => reject(new Error('图片无法解码')); image.src = data
      })
      if (size.width * size.height > 20_000_000) throw new Error('参考图不能超过 2000 万像素')
      setReferences(current => [...current, { uid: crypto.randomUUID(), name: file.name, data, ...size }].slice(0, 3))
    } catch (error) { setUploadError(error instanceof Error ? error.message : '上传图片失败') }
    finally { setUploading(false) }
    return Upload.LIST_IGNORE
  }

  return <div className="page-stack">
    <PageHeader
      title="图片生成"
      meta={isQwen ? 'Qwen Image 2.1 Turbo · NVFP4' : 'NitroFusion2 · Q4_K_M'}
      extra={!shared && <>
        <Button href={shareUrl} target="_blank" rel="noopener noreferrer">打开独立页面</Button>
        <Button onClick={async () => { try { await navigator.clipboard.writeText(shareUrl); setCopied(true) } catch { setCopied(false) } }}>{copied ? '已复制分享链接' : '复制分享链接'}</Button>
      </>}
    />
    {shared && !deployments.isLoading && !models.length && <Alert type="info" showIcon message="暂无可用的图片模型" description="请联系分享者启动图片服务，或确认此密钥已获准使用图片模型。" />}
    {error && <Alert type="error" showIcon message={error.message} />}
    {uploadError && <Alert type="error" showIcon message={uploadError} />}
    {switchTask.data?.error && <Alert type="error" showIcon message="模型切换失败" description={switchTask.data.error} />}
    <section className="images-studio-grid">
      <div className="images-controls-pane">
        <div className="images-model-bar">
          <Select aria-label="图片模型" style={{ width: '100%' }} value={model?.id} onChange={selectModel} disabled={switching} placeholder="尚未配置图片模型" options={models.map(d => ({ value: d.id, label: `${d.name} · ${d.status === 'running' ? '在线' : ['exited', 'stopped'].includes(d.status) ? '已停止' : d.status}` }))} />
          <div className="images-model-summary">
            <span>{isQwen ? '支持文生图与图生图（最多 3 张参考图）' : '默认 2 步文生图，图生图请切换 Qwen Turbo'}</span>
            <Tooltip title={isQwen ? 'NVFP4 扩散模型 + INT8 编码器 + BF16 VAE，固定 8 步 Euler / CFG 1。海报中文建议用引号标出标题。' : 'NitroFusion2 使用 CFG 0 与去蒸馏 LoRA，1–4 步快速出图。'}>
              <InfoCircleOutlined aria-label="模型采样说明" />
            </Tooltip>
          </div>
          {!shared && model && model.status !== 'running' && <Alert type="info" message="图片模型尚未运行" description="切换时会先停止其他生图模型以释放内存，模型文件和部署实例均保留。" action={<Button size="small" onClick={() => start.mutate()} loading={start.isPending || switching}>切换并启动</Button>} />}
          {switching && <Alert type="info" message="正在切换生图模型" description={switchTask.data?.log.trim().split('\n').at(-1) ?? '等待任务开始'} />}
          <Segmented aria-label="生成模式" block value={mode} onChange={setMode} options={[{ value: 'text', label: '文生图' }, { value: 'edit', label: '图生图', disabled: !profile.supports_edit }]} />
          {mode === 'edit' && <>
            <Upload accept="image/png,image/jpeg,image/webp" beforeUpload={addReference} disabled={uploading || references.length >= 3} listType="picture" fileList={references.map(r => ({ uid: r.uid, name: r.name, status: 'done', url: r.data }))} onRemove={file => setReferences(current => current.filter(r => r.uid !== file.uid))}>
              <Button loading={uploading} disabled={references.length >= 3}>上传参考图（最多 3 张）</Button>
            </Upload>
            <Typography.Text type="secondary">已选择 {references.length} / 3 张参考图（单张 ≤ 16 MiB）</Typography.Text>
          </>}
        </div>
        <Form form={form} initialValues={defaults} layout="vertical" onFinish={values => generate.mutate(values)}>
          <Form.Item className="images-prompt-item" name="prompt" label={mode === 'edit' ? '编辑指令' : '提示词'} rules={[{ required: true, whitespace: true, message: '请输入提示词或编辑指令' }]}>
            <Input.TextArea rows={4} maxLength={4000} showCount placeholder={mode === 'edit' ? '描述保留主体与修改细节，例如保持主体不变，将背景改为雪山' : '描述主体、场景、光线和画面构图'} />
          </Form.Item>
          <div className="images-param-row">
            <Form.Item name="steps" label="采样步数" className={isQwen ? 'images-locked-field' : undefined}><Select disabled={isQwen} options={profile.steps.map(n => ({ value: n, label: `${n} 步${isQwen ? ' · 模型固定' : n === profile.default_steps ? ' · 推荐' : ''}` }))} /></Form.Item>
            <Form.Item name="resolution" label="分辨率档位"><Select options={[1024, 1536, 2048].map(n => ({ value: n, label: `${n} × ${n} 等面积` }))} /></Form.Item>
          </div>
          <div className="images-param-row">
            <Form.Item name="aspect_ratio" label="画面比例"><Select options={['auto', '1:1', '4:3', '3:4', '16:9', '9:16', '3:2', '2:3', 'custom'].map(v => ({ value: v, label: v === 'auto' ? '自动' : v === 'custom' ? '自定义尺寸' : v }))} /></Form.Item>
            <Form.Item name="seed" label="随机种子"><InputNumber min={0} max={4294967295} precision={0} placeholder="留空随机" style={{ width: '100%' }} /></Form.Item>
          </div>
          {ratio === 'custom' && <div className="images-param-row">
            <Form.Item name="width" label="宽度（32 的倍数）"><InputNumber min={512} max={2816} step={32} style={{ width: '100%' }} /></Form.Item>
            <Form.Item name="height" label="高度（32 的倍数）"><InputNumber min={512} max={2816} step={32} style={{ width: '100%' }} /></Form.Item>
          </div>}
          <p className="images-dim-note">预计输出 {dimensions[0]} × {dimensions[1]} px（对齐至 32 倍数）</p>
          <Button type="primary" size="large" htmlType="submit" block loading={generate.isPending} disabled={model?.status !== 'running' || switching || uploading || (mode === 'edit' && !references.length)}>生成图片</Button>
        </Form>
      </div>

      <div className="images-stage-pane">
        <div className="images-stage-header">
          <h2>生成结果</h2>
          <Space size={8}>
            {current && <Tag bordered={false} className="meta-pill">{labels[current.status] ?? current.status}</Tag>}
            {current && !active(current) && <Popconfirm title="删除此生成记录和图片？" onConfirm={() => action.mutate({ id: current.id, operation: 'delete' })}><Button danger type="text" size="small">删除记录</Button></Popconfirm>}
          </Space>
        </div>
        {!current ? (
          <div className="images-preview-frame"><Empty description="输入提示词，开始创作第一张图片" /></div>
        ) : (
          <Space direction="vertical" size={12} style={{ width: '100%' }}>
            {active(current) && <><Progress percent={Math.round(current.progress)} status="active" /><Typography.Text>{current.log.trim().split('\n').at(-1) ?? '等待开始'}</Typography.Text><Button onClick={() => action.mutate({ id: current.id, operation: 'cancel' })} loading={action.isPending}>取消生成</Button></>}
            {current.error && <Alert type="error" showIcon message="生成失败" description={current.error} />}
            {result && <>
              <div className="images-preview-frame">
                <Image src={String(result.image_url)} alt={String(result.prompt)} />
              </div>
              {Boolean(result.prompt) && <p className="images-result-prompt">{String(result.prompt)}</p>}
              <div className="images-result-meta">
                <Typography.Text type="secondary" className="tabular-num">{String(result.width)} × {String(result.height)} · {String(result.model_name ?? models.find(d => d.id === current.deployment_id)?.name ?? '图片模型')} · {Number(result.reference_count ?? 0) > 0 ? `图生图 ${Number(result.reference_count)} 张` : '文生图'} · {String(result.steps)} 步 · {String(result.seconds)}s · 种子 {String(result.seed)}</Typography.Text>
                <Space wrap size={8}>
                  <Button href={`${String(result.image_url)}?download=true`}>下载 PNG</Button>
                  <Button onClick={() => reuse(current)}>复用参数与种子</Button>
                </Space>
              </div>
            </>}
            {['failed', 'cancelled', 'paused'].includes(current.status) && <Button onClick={() => action.mutate({ id: current.id, operation: 'resume' })} loading={action.isPending}>重新生成</Button>}
          </Space>
        )}

        <div className="images-history-strip">
          <h3>最近生成（{items.length}）</h3>
          {items.length > 0 ? (
            <div className="images-history-grid">
              {items.map(task => (
                <button
                  key={task.id}
                  type="button"
                  className={`images-history-tile${task.id === current?.id ? ' is-selected' : ''}`}
                  onClick={() => setFocused(task.id)}
                  aria-label={`查看${task.title} ${task.created_at}`}
                >
                  {task.status === 'succeeded' ? <img src={String(task.result.image_url)} alt={task.request.prompt} loading="lazy" /> : <div style={{ padding: '24px 0', textAlign: 'center', fontSize: 12 }}>{labels[task.status] ?? task.status}</div>}
                  <div className="images-history-caption">{task.request.prompt}</div>
                </button>
              ))}
            </div>
          ) : <Empty image={Empty.PRESENTED_IMAGE_SIMPLE} description="暂无历史记录" />}
        </div>
      </div>
    </section>
  </div>
}
