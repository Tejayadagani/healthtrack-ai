import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { ApiClientError, deleteSavedResult, fetchSavedResults, saveResult } from '@/api/client';
import type { SavedResult, SaveResultPayload } from '@/api/types';

export const SAVED_RESULTS_KEY = ['saved-results'] as const;

export function useSavedResults() {
  return useQuery({
    queryKey: SAVED_RESULTS_KEY,
    queryFn: fetchSavedResults,
  });
}

export function useSaveResult() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: SaveResultPayload) => saveResult(payload),
    onSuccess: (created) => {
      queryClient.setQueryData<SavedResult[]>(SAVED_RESULTS_KEY, (prev) => {
        if (!prev) return [created];
        if (prev.some((item) => item.id === created.id)) return prev;
        return [created, ...prev];
      });
      void queryClient.invalidateQueries({ queryKey: SAVED_RESULTS_KEY });
    },
  });
}

export function useDeleteSavedResult() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => deleteSavedResult(id),
    onSuccess: (_data, deletedId) => {
      queryClient.setQueryData<SavedResult[]>(SAVED_RESULTS_KEY, (prev) =>
        prev ? prev.filter((item) => item.id !== deletedId) : prev,
      );
      void queryClient.invalidateQueries({ queryKey: SAVED_RESULTS_KEY });
    },
    onError: (err) => {
      if (err instanceof ApiClientError && err.status === 404) {
        void queryClient.invalidateQueries({ queryKey: SAVED_RESULTS_KEY });
      }
    },
  });
}
