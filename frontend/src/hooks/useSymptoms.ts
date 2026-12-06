import { useQuery } from '@tanstack/react-query';
import { fetchSymptoms } from '@/api/client';

export function useSymptoms() {
  return useQuery({
    queryKey: ['symptoms'],
    queryFn: fetchSymptoms,
    staleTime: 1000 * 60 * 10,
  });
}
