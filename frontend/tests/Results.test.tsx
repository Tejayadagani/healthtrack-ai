import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiClientError } from '@/api/client';
import * as apiClient from '@/api/client';
import type { PredictResponse, SavedResult } from '@/api/types';
import { ToastProvider } from '@/components/ui/toast';
import type { StoredPredictionState } from '@/pages/Home';
import { Results } from '@/pages/Results';

const SAMPLE_RESULT: PredictResponse = {
  conditions: [
    { name: 'Fungal infection', confidence: 0.724, explanation: ['Itching', 'Skin rash'] },
    { name: 'Drug Reaction', confidence: 0.085, explanation: ['Skin rash'] },
    { name: 'Psoriasis', confidence: 0.042, explanation: [] },
  ],
  unrecognised: ['mystery_ache'],
  negated: ['High fever'],
  ambiguous: ['unclear nausea'],
  urgent: true,
  disclaimer: 'Not medical advice.',
  model_version: 'BernoulliNB:v1',
};

const SAMPLE_STATE: StoredPredictionState = {
  symptomsInput: 'itching, skin rash, no high fever',
  result: SAMPLE_RESULT,
};

function renderResults(
  latestPrediction: StoredPredictionState | null,
  onPredictionComplete = vi.fn(),
) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return {
    onPredictionComplete,
    ...render(
      <QueryClientProvider client={queryClient}>
        <ToastProvider>
          <MemoryRouter initialEntries={['/results']}>
            <Results
              latestPrediction={latestPrediction}
              onPredictionComplete={onPredictionComplete}
            />
          </MemoryRouter>
        </ToastProvider>
      </QueryClientProvider>,
    ),
  };
}

describe('Results page', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('renders >= 3 ordered conditions, exact percentages, disclaimer, urgent banner, and parsing notes', async () => {
    vi.spyOn(apiClient, 'fetchSavedResults').mockResolvedValue([]);
    renderResults(SAMPLE_STATE);

    expect(screen.getByText(/educational tool — not medical advice/i)).toBeInTheDocument();
    expect(screen.getByText(/seek urgent medical care/i)).toBeInTheDocument();
    expect(screen.getByText(/excluded negated terms: high fever/i)).toBeInTheDocument();
    expect(screen.getByText(/needs clarification.*unclear nausea/i)).toBeInTheDocument();
    expect(screen.getByText(/ignored unrecognised terms: mystery_ache/i)).toBeInTheDocument();

    const orderedHeadings = screen
      .getAllByRole('heading', { level: 2 })
      .filter((el) => el.textContent?.startsWith('#'));
    expect(orderedHeadings.map((el) => el.textContent)).toEqual([
      '#1Fungal infection',
      '#2Drug Reaction',
      '#3Psoriasis',
    ]);
    expect(screen.getAllByText('72.4%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('8.5%').length).toBeGreaterThanOrEqual(1);
    expect(screen.getAllByText('4.2%').length).toBeGreaterThanOrEqual(1);
  });

  it('saves once, prevents duplicate clicks, persists across remount, and resets if session expires', async () => {
    const user = userEvent.setup();
    const persistedItem: SavedResult = {
      id: 42,
      symptoms_input: SAMPLE_STATE.symptomsInput,
      conditions: SAMPLE_RESULT.conditions,
      unrecognised: SAMPLE_RESULT.unrecognised,
      urgent: true,
      model_version: 'BernoulliNB:v1',
      created_at: '2026-12-06T12:00:00Z',
    };

    const serverRecords: SavedResult[] = [];
    vi.spyOn(apiClient, 'fetchSavedResults').mockImplementation(async () => [...serverRecords]);
    let resolveSave: ((val: SavedResult) => void) | undefined;
    const saveMock = vi.spyOn(apiClient, 'saveResult').mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveSave = (val: SavedResult) => {
            serverRecords.push(val);
            resolve(val);
          };
        }),
    );

    const { unmount } = renderResults(SAMPLE_STATE);
    const saveBtn = await screen.findByRole('button', { name: /save results/i });
    await user.click(saveBtn);
    expect(screen.getByRole('button', { name: /saving/i })).toBeDisabled();
    await user.click(screen.getByRole('button', { name: /saving/i }));
    expect(saveMock).toHaveBeenCalledTimes(1);

    resolveSave!(persistedItem);
    await waitFor(() => {
      expect(screen.getByRole('button', { name: /^saved$/i })).toBeDisabled();
    });

    // Remount (simulating page reload): persisted server record restores Saved state.
    unmount();
    const remounted = renderResults(SAMPLE_STATE);
    expect(await screen.findByRole('button', { name: /^saved$/i })).toBeDisabled();
    expect(screen.getByText(/saved to your current session/i)).toBeInTheDocument();

    // Expired/cleared session on subsequent reload: server returns [], button becomes enabled again.
    remounted.unmount();
    serverRecords.length = 0;
    renderResults(SAMPLE_STATE);
    expect(await screen.findByRole('button', { name: /save results/i })).toBeEnabled();
  });

  it('displays error on save failure and supports refreshing predictions on 409 conflict', async () => {
    const user = userEvent.setup();
    vi.spyOn(apiClient, 'fetchSavedResults').mockResolvedValue([]);
    vi.spyOn(apiClient, 'saveResult')
      .mockRejectedValueOnce(new ApiClientError('Server busy', { status: 500 }))
      .mockRejectedValueOnce(
        new ApiClientError('Model updated on server', {
          status: 409,
          errorCode: 'model_version_mismatch',
          hint: 'Refresh predictions before saving.',
        }),
      );
    const freshResult: PredictResponse = { ...SAMPLE_RESULT, model_version: 'BernoulliNB:v2' };
    const predictMock = vi.spyOn(apiClient, 'predictSymptoms').mockResolvedValue(freshResult);

    const { onPredictionComplete } = renderResults(SAMPLE_STATE);

    // 500 failure keeps Save button enabled and shows error message.
    await user.click(screen.getByRole('button', { name: /save results/i }));
    expect((await screen.findAllByText('Server busy')).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByRole('button', { name: /save results/i })).toBeEnabled();

    // 409 conflict shows conflict banner and Refresh predictions button.
    await user.click(screen.getByRole('button', { name: /save results/i }));
    expect((await screen.findAllByText('Model updated on server')).length).toBeGreaterThanOrEqual(
      1,
    );
    const refreshBtn = screen.getByRole('button', { name: /refresh predictions/i });
    await user.click(refreshBtn);

    await waitFor(() => {
      expect(predictMock).toHaveBeenCalledWith(SAMPLE_STATE.symptomsInput);
      expect(onPredictionComplete).toHaveBeenCalledWith({
        symptomsInput: SAMPLE_STATE.symptomsInput,
        result: freshResult,
      });
    });
  });
});
