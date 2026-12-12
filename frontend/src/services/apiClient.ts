export class ApiError extends Error {
  readonly status: number
  readonly code: string
  readonly requestId?: string
  constructor(message: string, status: number, code = 'NETWORK_ERROR', requestId?: string) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.requestId = requestId
  }
}

const base = (import.meta.env?.VITE_API_BASE_URL || '').replace(/\/+$/, '')
const ROOT = `${base}/api/v1`

export function query(params: Record<string, string | number | undefined | null>): string {
  const search = new URLSearchParams()
  Object.entries(params).forEach(([key, value]) => { if (value !== undefined && value !== null && value !== '') search.set(key, String(value)) })
  return search.size ? `?${search}` : ''
}

export async function apiRequest<T>(path: string, options: { method?: 'GET' | 'POST'; body?: unknown; signal?: AbortSignal; timeoutMs?: number } = {}): Promise<T> {
  const controller = new AbortController()
  const onAbort = () => controller.abort()
  options.signal?.addEventListener('abort', onAbort, { once: true })
  if (options.signal?.aborted) controller.abort()
  const timer = globalThis.setTimeout(() => controller.abort(), options.timeoutMs ?? 15000)
  try {
    const response = await fetch(`${ROOT}${path}`, {
      method: options.method ?? 'GET',
      headers: { Accept: 'application/json', ...(options.body === undefined ? {} : { 'Content-Type': 'application/json' }) },
      body: options.body === undefined ? undefined : JSON.stringify(options.body),
      signal: controller.signal,
    })
    const data: unknown = await response.json().catch(() => null)
    if (!response.ok) {
      const envelope = data as { error?: { code?: string; message?: string }; request_id?: string } | null
      throw new ApiError(envelope?.error?.message || `HTTP ${response.status}`, response.status, envelope?.error?.code, envelope?.request_id || response.headers.get('X-Request-ID') || undefined)
    }
    return data as T
  } catch (error) {
    if (error instanceof ApiError) throw error
    if (error instanceof DOMException && error.name === 'AbortError') {
      if (options.signal?.aborted) throw error
      throw new ApiError('The request timed out. Try again.', 0, 'TIMEOUT')
    }
    throw new ApiError('Cannot reach the analytical API. Check that FastAPI is running.', 0)
  } finally {
    globalThis.clearTimeout(timer)
    options.signal?.removeEventListener('abort', onAbort)
  }
}

export const get = <T,>(path: string, signal?: AbortSignal) => apiRequest<T>(path, { signal })
export const post = <T,>(path: string, body: unknown, signal?: AbortSignal) => apiRequest<T>(path, { method: 'POST', body, signal })
