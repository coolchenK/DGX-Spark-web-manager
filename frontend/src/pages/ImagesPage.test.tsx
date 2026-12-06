import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { api } from '../api/client'
import { ImagesPage } from './ImagesPage'

afterEach(() => vi.restoreAllMocks())

it('submits NitroFusion2 two-step defaults without reference images', async () => {
  vi.spyOn(api, 'get').mockImplementation(async path => path === '/api/deployments' ? [{ id: 'nitro', name: 'NitroFusion2 Q4_K_M', runtime: 'viggle', status: 'running' }] as never : [] as never)
  const post = vi.spyOn(api, 'post').mockResolvedValue({ id: 'job' })
  const cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={cache}><ImagesPage /></QueryClientProvider>)
  await waitFor(() => expect(screen.getByRole('button', { name: '生成图片' })).toBeEnabled())
  fireEvent.change(screen.getByLabelText('提示词'), { target: { value: 'A paper boat on calm water' } })
  fireEvent.click(screen.getByRole('button', { name: '生成图片' }))
  await waitFor(() => expect(post).toHaveBeenCalledWith('/api/images', expect.objectContaining({ prompt: 'A paper boat on calm water', steps: 2, seed: null, resolution: 1024, images: [], deployment_id: 'nitro' })))
  cache.clear()
})

it('uses Qwen eight-step defaults and requires a reference in image editing mode', async () => {
  vi.spyOn(api, 'get').mockImplementation(async path => path === '/api/deployments' ? [{ id: 'qwen', name: 'Qwen Image Turbo', runtime: 'viggle', status: 'running', image_studio: { family: 'qwen-turbo', supports_edit: true, default_steps: 8, steps: [8] } }] as never : [] as never)
  const post = vi.spyOn(api, 'post').mockResolvedValue({ id: 'job' })
  const cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={cache}><ImagesPage /></QueryClientProvider>)
  await waitFor(() => expect(screen.getByLabelText('采样步数')).toBeDisabled())
  fireEvent.change(screen.getByLabelText('提示词'), { target: { value: 'A blue cup' } })
  fireEvent.click(screen.getByRole('button', { name: '生成图片' }))
  await waitFor(() => expect(post).toHaveBeenCalledWith('/api/images', expect.objectContaining({ steps: 8, images: [], deployment_id: 'qwen' })))
  fireEvent.click(screen.getByText('图生图', { exact: true }))
  expect(screen.getByRole('button', { name: '上传参考图（最多 3 张）' })).toBeEnabled()
  expect(screen.getByLabelText('编辑指令')).toBeVisible()
  expect(screen.getByRole('button', { name: '生成图片' })).toBeDisabled()
  cache.clear()
})

it('uses only share endpoints and hides deployment controls for visitors', async () => {
  const adminGet = vi.spyOn(api, 'get')
  const get = vi.fn(async (path: string) => path.endsWith('/models') ? [{ id: 'qwen', name: 'Qwen Image', runtime: 'viggle', status: 'running', image_studio: { family: 'qwen-turbo', supports_edit: true, default_steps: 8, steps: [8] } }] : [])
  const post = vi.fn().mockResolvedValue({ id: 'job' })
  const shareClient = { get, post, delete: vi.fn() } as unknown as Pick<typeof api, 'get' | 'post' | 'delete'>
  const cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={cache}><ImagesPage shareClient={shareClient} /></QueryClientProvider>)
  await waitFor(() => expect(screen.getByRole('button', { name: '生成图片' })).toBeEnabled())
  expect(adminGet).not.toHaveBeenCalled()
  expect(screen.queryByText('切换并启动')).not.toBeInTheDocument()
  expect(screen.queryByText('打开独立页面')).not.toBeInTheDocument()
  fireEvent.change(screen.getByLabelText('提示词'), { target: { value: 'A blue cup' } })
  fireEvent.click(screen.getByRole('button', { name: '生成图片' }))
  await waitFor(() => expect(post).toHaveBeenCalledWith('/api/image-share/images', expect.objectContaining({ deployment_id: 'qwen', steps: 8 })))
  fireEvent.click(screen.getByText('图生图', { exact: true }))
  expect(screen.getByRole('button', { name: '上传参考图（最多 3 张）' })).toBeVisible()
  cache.clear()
})

it('keeps a reused image-edit task in edit mode and requires reupload instead of silently doing text-to-image', async () => {
  vi.spyOn(api, 'get').mockImplementation(async path => path === '/api/deployments'
    ? [{ id: 'qwen', name: 'Qwen Image', runtime: 'viggle', status: 'running', image_studio: { family: 'qwen-turbo', supports_edit: true, default_steps: 8, steps: [8] } }] as never
    : [{ id: 'edit', title: '图片编辑', status: 'succeeded', request: { prompt: 'change the color' }, deployment_id: 'qwen', result: { image_url: '/api/images/edit/output', reference_count: 1, seed: 42 }, created_at: 'today' }] as never)
  const cache = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  render(<QueryClientProvider client={cache}><ImagesPage /></QueryClientProvider>)
  fireEvent.click(await screen.findByRole('button', { name: '复用参数与种子' }))
  expect(screen.getByLabelText('编辑指令')).toHaveValue('change the color')
  expect(screen.getByRole('button', { name: '上传参考图（最多 3 张）' })).toBeVisible()
  expect(screen.getByRole('button', { name: '生成图片' })).toBeDisabled()
  cache.clear()
})
