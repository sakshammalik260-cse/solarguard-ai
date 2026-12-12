export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

function getBaseUrl(): string {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (!configured) {
    return '';
  }
  return configured.replace(/\/+$/, '');
}

export async function apiGet<T>(path: string, signal?: AbortSignal): Promise<T> {
  const normalizedPath = path.startsWith('/') ? path : `/${path}`;
  const url = `${getBaseUrl()}${normalizedPath}`;

  const response = await fetch(url, {
    method: 'GET',
    headers: {
      Accept: 'application/json',
    },
    signal,
  });

  if (!response.ok) {
    throw new ApiError(`Request failed with HTTP ${response.status}`, response.status);
  }

  return (await response.json()) as T;
}
