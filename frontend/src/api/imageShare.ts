import { ApiError } from './client'

export const imageSharePrefix = '/api/image-share'

export async function imageShareRequest<T>(path: string, options: RequestInit = {}): Promise<T> {
  const response = await fetch(path, { ...options, credentials: 'same-origin', cache: 'no-store' })
  if (response.status === 204) return undefined as T
  const body = await response.json()
  if (!response.ok) throw new ApiError(response.status, typeof body.detail === 'string' ? body.detail : '请求失败，请稍后重试')
  return body as T
}

export function imageShareClient(csrf: string, onExpired: () => void) {
  const request = async <T,>(path: string, method: string, body?: unknown): Promise<T> => {
    try {
      return await imageShareRequest<T>(path, {
        method, headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf },
        body: body === undefined ? undefined : JSON.stringify(body),
      })
    } catch (error) {
      if (error instanceof ApiError && error.status === 401) onExpired()
      throw error
    }
  }
  return {
    get: <T,>(path: string) => request<T>(path, 'GET'),
    post: <T,>(path: string, body?: unknown) => request<T>(path, 'POST', body),
    delete: <T,>(path: string) => request<T>(path, 'DELETE'),
  }
}
