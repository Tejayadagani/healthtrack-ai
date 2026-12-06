import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { ApiClientError } from '@/api/client';
import * as apiClient from '@/api/client';
import type { SavedResult } from '@/api/types';
import { ToastProvider } from '@/components/ui/toast';
import { Saved } from '@/pages/Saved';

const SAVED_FIXTURES: SavedResult[] = [
  {
    id: 101,
    symptoms_input: 'chest pain, breathlessness',
    conditions: [
      { name: 'Heart attack', confidence: 0.912, explanation: ['Chest pain'] },
      { name: 'Pneumonia', confidence: 0.041, explanation: ['Breathlessness'] },
      { name: 'Bronchial Asthma', confidence: 0.019, explanation: [] },
    ],
    unrecognised: [],
    urgent: true,
    model_version: 'BernoulliNB:v1',
    created_at: '2026-12-06T11:30:00Z',
  },
  {
    id: 102,
    symptoms_input: 'itching, skin rash',
    conditions: [
      { name: 'Fungal infection', confidence: 0.85, explanation: ['Itching'] },
      { name: 'Acne', confidence: 0.05, explanation: ['Skin rash'] },
      { name: 'Psoriasis', confidence: 0.03, explanation: [] },
    ],
    unrecognised: [],
    urgent: false,
    model_version: 'BernoulliNB:v1',
    created_at: '2026-12-06T10:30:00Z',
  },
];

function renderSaved() {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false }, mutations: { retry: false } },
  });
  return render(
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <MemoryRouter initialEntries={['/saved']}>
          <Saved />
        </MemoryRouter>
      </ToastProvider>
    </QueryClientProvider>,
  );
}

describe('Saved page', () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it('shows loading state, renders empty state when zero records exist', async () => {
    let resolveList: ((rows: SavedResult[]) => void) | undefined;
    vi.spyOn(apiClient, 'fetchSavedResults').mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveList = resolve;
        }),
    );

    renderSaved();
    expect(screen.getByLabelText(/loading saved results/i)).toBeInTheDocument();

    resolveList!([]);
    expect(await screen.findByText(/no saved results yet/i)).toBeInTheDocument();
  });

  it('handles network failure and retries successfully', async () => {
    const user = userEvent.setup();
    const fetchMock = vi
      .spyOn(apiClient, 'fetchSavedResults')
      .mockRejectedValueOnce(
        new ApiClientError('Network connection issue.', { isNetworkError: true }),
      )
      .mockResolvedValueOnce(SAVED_FIXTURES);

    renderSaved();
    expect(await screen.findByRole('alert')).toHaveTextContent(/network connection issue/i);

    await user.click(screen.getByRole('button', { name: /try again/i }));
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledTimes(2);
      expect(screen.getByText('chest pain, breathlessness')).toBeInTheDocument();
      expect(screen.getByText('Heart attack')).toBeInTheDocument();
      expect(screen.getByText('91.2%')).toBeInTheDocument();
      expect(screen.getByText(/urgent symptoms/i)).toBeInTheDocument();
    });
  });

  it('deletes an item, handles delete failures, and handles session expiration (404 refresh)', async () => {
    const user = userEvent.setup();
    const fetchMock = vi.spyOn(apiClient, 'fetchSavedResults').mockResolvedValue(SAVED_FIXTURES);
    const deleteMock = vi
      .spyOn(apiClient, 'deleteSavedResult')
      .mockRejectedValueOnce(new ApiClientError('Database unavailable', { status: 500 }))
      .mockRejectedValueOnce(new ApiClientError('Saved result not found', { status: 404 }))
      .mockResolvedValueOnce(undefined);

    renderSaved();
    expect(await screen.findByText('chest pain, breathlessness')).toBeInTheDocument();

    // First delete fails with 500 -> error alert displayed, item stays.
    await user.click(
      screen.getByRole('button', { name: /delete saved result chest pain, breathlessness/i }),
    );
    expect(await screen.findByRole('alert')).toHaveTextContent('Database unavailable');
    expect(screen.getByText('chest pain, breathlessness')).toBeInTheDocument();

    // Second delete hits 404 (expired session) -> shows session-expired hint & refreshes to [].
    fetchMock.mockResolvedValueOnce([]);
    await user.click(
      screen.getByRole('button', { name: /delete saved result chest pain, breathlessness/i }),
    );
    expect(await screen.findByText(/your session expired/i)).toBeInTheDocument();
    expect(await screen.findByText(/no saved results yet/i)).toBeInTheDocument();

    expect(deleteMock).toHaveBeenCalledTimes(2);
  });
});
