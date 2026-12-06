import { useEffect, useMemo, useState } from 'react'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Alert, Button, Form, Input, Spin, Typography } from 'antd'
import { ApiError } from '../api/client'
import { imageShareClient, imageSharePrefix, imageShareRequest } from '../api/imageShare'
import { ImagesPage } from './ImagesPage'

export function ImageSharePage() {
  const [csrf, setCsrf] = useState<string>()
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string>()
  // A separate cache prevents admin history, or the previous visitor's images, flashing here.
  const cache = useMemo(() => new QueryClient({ defaultOptions: {
    queries: { retry: false, refetchOnWindowFocus: true }, mutations: { retry: false },
  } }), [csrf])
  useEffect(() => () => cache.clear(), [cache])
  const transport = useMemo(() => imageShareClient(csrf ?? '', () => {
    setCsrf(undefined); setError('API Key 已失效或登录已过期，请重新登录')
  }), [csrf])

  useEffect(() => {
    let mounted = true
    imageShareRequest<{ csrf_token: string }>(`${imageSharePrefix}/session`)
      .then(data => { if (mounted) setCsrf(data.csrf_token) })
      .catch(error => { if (mounted && !(error instanceof ApiError && error.status === 401)) setError(error.message) })
      .finally(() => { if (mounted) setLoading(false) })
    return () => { mounted = false }
  }, [])

  async function login(values: { key: string }) {
    setLoading(true); setError(undefined)
    try {
      const data = await imageShareRequest<{ csrf_token: string }>(`${imageSharePrefix}/session`, {
        method: 'POST', headers: { Authorization: `Bearer ${values.key.trim()}` },
      })
      setCsrf(data.csrf_token)
    } catch (error) { setError(error instanceof Error ? error.message : '登录失败') }
    finally { setLoading(false) }
  }

  async function logout() {
    try {
      await imageShareRequest(`${imageSharePrefix}/session`, { method: 'DELETE', headers: { 'X-CSRF-Token': csrf ?? '' } })
      setCsrf(undefined); setError(undefined)
    } catch (error) { setError(error instanceof Error ? error.message : '退出失败') }
  }

  if (loading && !csrf) return <main className="full-page-state"><Spin tip="正在验证密钥" /></main>
  if (!csrf) return <main className="share-login-shell">
    <section className="share-login-card">
      <Typography.Title level={2}>图片创作</Typography.Title>
      <Typography.Paragraph type="secondary">输入分享者提供的 API Key，即可生成图片或上传参考图进行编辑。此入口无需管理后台账号。</Typography.Paragraph>
      {error && <Alert type="error" showIcon message={error} style={{ marginBottom: 16 }} />}
      <Form layout="vertical" onFinish={login}>
        <Form.Item name="key" label="API Key" rules={[{ required: true, whitespace: true, message: '请输入 API Key' }]}>
          <Input.Password autoComplete="off" maxLength={512} placeholder="输入现有 API Key" />
        </Form.Item>
        <Button type="primary" htmlType="submit" block loading={loading}>进入图片创作</Button>
      </Form>
      <Typography.Paragraph type="secondary" style={{ marginTop: 16 }}>记录按密钥保存；共用同一个密钥的人可以看到彼此的图片。使用公共设备后请退出。</Typography.Paragraph>
    </section>
  </main>

  return <QueryClientProvider client={cache}><main className="share-studio-shell">
    <div className="share-studio-bar">
      <Typography.Text type="secondary">API Key 已认证 · 仅显示此密钥的记录</Typography.Text>
      <Button onClick={logout}>退出 / 更换密钥</Button>
    </div>
    {error && <Alert type="error" message={error} />}
    <ImagesPage key={csrf} shareClient={transport} />
  </main></QueryClientProvider>
}
