import { fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'
import { ImageSharePage } from './ImageSharePage'

// The studio itself is exercised in ImagesPage.test; here test the independent auth boundary.
vi.mock('./ImagesPage', () => ({ ImagesPage: () => <div>Share studio</div> }))
afterEach(() => vi.unstubAllGlobals())

it('logs in using a header, restores only the image session and clears the studio on logout', async () => {
  const fetchMock = vi.fn(async (_path: string, options?: RequestInit) => {
    if (options?.method === 'POST') return new Response(JSON.stringify({ csrf_token: 'image-csrf' }), { status: 200 })
    if (options?.method === 'DELETE') return new Response(null, { status: 204 })
    return new Response(JSON.stringify({ detail: 'login required' }), { status: 401 })
  })
  vi.stubGlobal('fetch', fetchMock)
  render(<ImageSharePage />)
  await screen.findByLabelText('API Key')
  fireEvent.change(screen.getByLabelText('API Key'), { target: { value: 'dgx_test_secret' } })
  fireEvent.click(screen.getByRole('button', { name: '进入图片创作' }))
  await screen.findByText('Share studio')
  expect(fetchMock).toHaveBeenCalledWith('/api/image-share/session', expect.objectContaining({ method: 'POST', headers: { Authorization: 'Bearer dgx_test_secret' } }))
  expect(fetchMock.mock.calls.every(([path]) => path === '/api/image-share/session')).toBe(true)
  expect(localStorage.getItem('dgx_test_secret')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '退出 / 更换密钥' }))
  await waitFor(() => expect(screen.queryByText('Share studio')).not.toBeInTheDocument())
  expect(screen.getByLabelText('API Key')).toHaveValue('')
})
