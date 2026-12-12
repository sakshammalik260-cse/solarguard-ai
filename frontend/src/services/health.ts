import { get } from './apiClient';
import type { HealthResponse } from '../types/health';

export function fetchBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return get<HealthResponse>('/health', signal);
}
