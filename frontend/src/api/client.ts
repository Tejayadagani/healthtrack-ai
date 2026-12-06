import type {
  HealthStatus,
  PredictResponse,
  SaveResultPayload,
  SavedResult,
  SymptomItem,
} from '@/api/types';
import { NETWORK_ERROR_MESSAGE, PREDICTION_UNAVAILABLE_MESSAGE } from '@/lib/validation';

export class ApiClientError extends Error {
  readonly status: number;
  readonly errorCode: string;
  readonly isNetworkError: boolean;
  readonly hint?: string;

  constructor(
    message: string,
    options: {
      status?: number;
      errorCode?: string;
      isNetworkError?: boolean;
      hint?: string;
    } = {},
  ) {
    super(message);
    this.name = 'ApiClientError';
    this.status = options.status ?? 0;
    this.errorCode = options.errorCode ?? 'unknown_error';
    this.isNetworkError = options.isNetworkError ?? false;
    this.hint = options.hint;
  }
}

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? '';

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE}${path}`, {
      ...init,
      credentials: 'include',
      headers: {
        'Content-Type': 'application/json',
        ...init?.headers,
      },
    });
  } catch {
    throw new ApiClientError(NETWORK_ERROR_MESSAGE, {
      errorCode: 'network_error',
      isNetworkError: true,
    });
  }

  if (!response.ok) {
    let detail =
      path === '/api/predict'
        ? PREDICTION_UNAVAILABLE_MESSAGE
        : `Request failed (HTTP ${response.status}). Please try again.`;
    let errorCode = 'api_error';
    let hint: string | undefined;
    try {
      const payload = (await response.json()) as {
        detail?: string;
        error_code?: string;
        hint?: string;
      };
      if (typeof payload.detail === 'string' && payload.detail.trim()) {
        detail = payload.detail;
      }
      if (typeof payload.error_code === 'string') {
        errorCode = payload.error_code;
      }
      if (typeof payload.hint === 'string' && payload.hint.trim()) {
        hint = payload.hint;
      }
    } catch {
      // Fall back to safe message when response is not JSON.
    }
    throw new ApiClientError(detail, { status: response.status, errorCode, hint });
  }

  if (response.status === 204) {
    return undefined as T;
  }
  return (await response.json()) as T;
}

export function predictSymptoms(symptoms: string): Promise<PredictResponse> {
  return requestJson<PredictResponse>('/api/predict', {
    method: 'POST',
    body: JSON.stringify({ symptoms }),
  });
}

export function fetchSymptoms(): Promise<SymptomItem[]> {
  return requestJson<SymptomItem[]>('/api/symptoms');
}

export function fetchSavedResults(): Promise<SavedResult[]> {
  return requestJson<SavedResult[]>('/api/results');
}

export function saveResult(payload: SaveResultPayload): Promise<SavedResult> {
  return requestJson<SavedResult>('/api/results', {
    method: 'POST',
    body: JSON.stringify(payload),
  });
}

export function deleteSavedResult(id: number): Promise<void> {
  return requestJson<void>(`/api/results/${id}`, {
    method: 'DELETE',
  });
}

export function fetchHealth(): Promise<HealthStatus> {
  return requestJson<HealthStatus>('/api/health');
}
