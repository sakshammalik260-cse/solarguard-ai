import { apiGet } from './apiClient';
import type { HealthResponse } from '../types/health';

export function fetchBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return apiGet<HealthResponse>('/api/v1/health', signal);
}
