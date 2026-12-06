import { z } from 'zod';

export const EMPTY_SYMPTOMS_MESSAGE = 'Please enter at least one symptom';
export const PREDICTION_UNAVAILABLE_MESSAGE = 'Unable to predict conditions at this time';
export const NETWORK_ERROR_MESSAGE =
  'Network connection issue. Please check your connection and try again.';

export const MAX_INPUT_CHARS = 500;
export const MAX_SYMPTOMS = 20;

export function parseSymptomTokens(raw: string): string[] {
  return raw
    .split(/[,\n\r;]+|\s+\band\b\s+/i)
    .map((part) => part.trim().replace(/^[.,;:-]+|[.,;:-]+$/g, ''))
    .filter((part) => part.length > 0 && part.toLowerCase() !== 'and');
}

export const symptomFormSchema = z.object({
  symptoms: z
    .string()
    .transform((val) => val.trim())
    .refine((val) => val.length > 0, {
      message: EMPTY_SYMPTOMS_MESSAGE,
    })
    .refine((val) => parseSymptomTokens(val).length > 0, {
      message: EMPTY_SYMPTOMS_MESSAGE,
    })
    .refine((val) => val.length <= MAX_INPUT_CHARS, {
      message: `Please keep input under ${MAX_INPUT_CHARS} characters`,
    })
    .refine((val) => parseSymptomTokens(val).length <= MAX_SYMPTOMS, {
      message: `Please enter at most ${MAX_SYMPTOMS} symptoms`,
    }),
});

export type SymptomFormValues = z.infer<typeof symptomFormSchema>;
