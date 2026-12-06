import { useMutation } from '@tanstack/react-query';
import { predictSymptoms } from '@/api/client';

export function usePredict() {
  return useMutation({
    mutationFn: (symptoms: string) => predictSymptoms(symptoms),
  });
}
