import { afterEach, describe, expect, it, vi } from 'vitest';
import {
  ApiClientError,
  deleteSavedResult,
  fetchSavedResults,
  predictSymptoms,
  saveResult,
} from '@/api/client';
import { NETWORK_ERROR_MESSAGE, PREDICTION_UNAVAILABLE_MESSAGE } from '@/lib/validation';

describe('API client error handling', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it.each([
    [422, { detail: 'Please enter at least one symptom', error_code: 'empty_symptoms' }],
    [403, { detail: 'Untrusted origin', error_code: 'forbidden_origin' }],
    [409, { detail: 'Model mismatch', error_code: 'model_version_mismatch', hint: 'Refresh' }],
    [429, { detail: 'Too many requests', error_code: 'rate_limit_exceeded' }],
    [500, { detail: 'Unexpected server error', error_code: 'internal_error' }],
    [503, { detail: PREDICTION_UNAVAILABLE_MESSAGE, error_code: 'model_unavailable' }],
  ])('parses structured HTTP %i error payloads cleanly', async (status, body) => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify(body), {
          status,
          headers: { 'Content-Type': 'application/json' },
        }),
      ),
    );

    try {
      await predictSymptoms('fever');
      expect.fail('Expected ApiClientError');
    } catch (err) {
      expect(err).toBeInstanceOf(ApiClientError);
      const apiErr = err as ApiClientError;
      expect(apiErr.status).toBe(status);
      expect(apiErr.message).toBe(body.detail);
      expect(apiErr.errorCode).toBe(body.error_code);
    }
  });

  it('handles HTTP 404, 429 Retry-After, non-JSON error responses, and network failure safely', async () => {
    vi.stubGlobal(
      'fetch',
      vi
        .fn()
        .mockResolvedValueOnce(
          new Response(JSON.stringify({ detail: 'Saved result not found' }), {
            status: 404,
            headers: { 'Content-Type': 'application/json' },
          }),
        )
        .mockResolvedValueOnce(
          new Response('<html>502 Bad Gateway</html>', {
            status: 502,
            headers: { 'Content-Type': 'text/html' },
          }),
        )
        .mockResolvedValueOnce(
          new Response('Rate limited', {
            status: 429,
            headers: { 'Retry-After': '60' },
          }),
        )
        .mockRejectedValueOnce(new TypeError('Failed to fetch')),
    );

    await expect(deleteSavedResult(999)).rejects.toMatchObject({
      status: 404,
      message: 'Saved result not found',
    });

    await expect(predictSymptoms('cough')).rejects.toMatchObject({
      status: 502,
      message: PREDICTION_UNAVAILABLE_MESSAGE,
    });

    await expect(saveResult({ symptoms_input: 'cough' })).rejects.toMatchObject({
      status: 429,
      hint: 'Please wait 60 seconds before trying again.',
    });

    await expect(fetchSavedResults()).rejects.toMatchObject({
      isNetworkError: true,
      message: NETWORK_ERROR_MESSAGE,
    });
  });
});
