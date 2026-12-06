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

function getStatusFallback(
  path: string,
  status: number,
  retryAfterHeader: string | null,
): { detail: string; errorCode: string; hint?: string } {
  if (status === 403) {
    return {
      detail: 'Request blocked due to untrusted origin.',
      errorCode: 'forbidden_origin',
    };
  }
  if (status === 404) {
    return {
      detail: 'Saved result not found.',
      errorCode: 'not_found',
    };
  }
  if (status === 409) {
    return {
      detail: 'The symptom model was updated. Refresh predictions to save.',
      errorCode: 'model_version_mismatch',
      hint: 'Click "Refresh predictions" to re-run with the active model.',
    };
  }
  if (status === 429) {
    const retryHint = retryAfterHeader
      ? `Please wait ${retryAfterHeader} seconds before trying again.`
      : undefined;
    return {
      detail: 'Too many requests. Please wait a moment and try again.',
      errorCode: 'rate_limit_exceeded',
      hint: retryHint,
    };
  }
  if (path === '/api/predict') {
    return {
      detail: PREDICTION_UNAVAILABLE_MESSAGE,
      errorCode: status === 503 ? 'model_unavailable' : 'prediction_unavailable',
    };
  }
  if (status === 503) {
    return {
      detail: 'The service is temporarily unavailable. Please try again shortly.',
      errorCode: 'service_unavailable',
    };
  }
  return {
    detail: `Request failed (HTTP ${status}). Please try again.`,
    errorCode: 'api_error',
  };
}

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
    const fallback = getStatusFallback(path, response.status, response.headers.get('Retry-After'));
    let detail = fallback.detail;
    let errorCode = fallback.errorCode;
    let hint = fallback.hint;
    try {
      const payload = (await response.json()) as {
        detail?: unknown;
        error_code?: unknown;
        hint?: unknown;
      };
      if (typeof payload.detail === 'string' && payload.detail.trim()) {
        detail = payload.detail;
      }
      if (typeof payload.error_code === 'string' && payload.error_code.trim()) {
        errorCode = payload.error_code;
      }
      if (typeof payload.hint === 'string' && payload.hint.trim()) {
        hint = payload.hint;
      }
    } catch {
      // Non-JSON error bodies fall back safely to status-specific messages above.
    }
    throw new ApiClientError(detail, { status: response.status, errorCode, hint });
  }

  if (response.status === 204) {
    return undefined as T;
  }

  try {
    return (await response.json()) as T;
  } catch {
    throw new ApiClientError(
      path === '/api/predict'
        ? PREDICTION_UNAVAILABLE_MESSAGE
        : 'Received an unexpected response from the server. Please try again.',
      { status: response.status, errorCode: 'invalid_json' },
    );
  }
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
