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
