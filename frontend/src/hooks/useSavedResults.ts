import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import { deleteSavedResult, fetchSavedResults, saveResult } from '@/api/client';
import type { SaveResultPayload } from '@/api/types';

const RESULTS_KEY = ['saved-results'] as const;

export function useSavedResults() {
  return useQuery({
    queryKey: RESULTS_KEY,
    queryFn: fetchSavedResults,
  });
}

export function useSaveResult() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (payload: SaveResultPayload) => saveResult(payload),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: RESULTS_KEY });
    },
  });
}

export function useDeleteSavedResult() {
  const queryClient = useQueryClient();
  return useMutation({
    mutationFn: (id: number) => deleteSavedResult(id),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: RESULTS_KEY });
    },
  });
}
