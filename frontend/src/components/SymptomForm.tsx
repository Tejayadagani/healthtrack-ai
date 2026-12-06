import * as React from 'react';
import { zodResolver } from '@hookform/resolvers/zod';
import { Search, Loader2 } from 'lucide-react';
import { useForm } from 'react-hook-form';
import type { SymptomItem } from '@/api/types';
import { SymptomChips } from '@/components/SymptomChips';
import { Button } from '@/components/ui/button';
import { symptomFormSchema, type SymptomFormValues } from '@/lib/validation';

interface SymptomFormProps {
  availableSymptoms: SymptomItem[];
  isLoading: boolean;
  onSubmitSymptoms: (symptoms: string) => void;
  defaultValue?: string;
}

export function SymptomForm({
  availableSymptoms,
  isLoading,
  onSubmitSymptoms,
  defaultValue = '',
}: SymptomFormProps) {
  const {
    register,
    handleSubmit,
    setValue,
    watch,
    formState: { errors },
  } = useForm<SymptomFormValues>({
    resolver: zodResolver(symptomFormSchema),
    defaultValues: { symptoms: defaultValue },
  });

  const currentValue = watch('symptoms') ?? '';
  const [showSuggestions, setShowSuggestions] = React.useState(false);

  const activeSegment = React.useMemo(() => {
    const segments = currentValue.split(',');
    return (segments[segments.length - 1] ?? '').trim().toLowerCase();
  }, [currentValue]);

  const suggestions = React.useMemo(() => {
    if (!activeSegment || activeSegment.length < 2) return [];
    return availableSymptoms
      .filter((item) => item.display_name.toLowerCase().includes(activeSegment))
      .slice(0, 6);
  }, [activeSegment, availableSymptoms]);

  const appendSymptom = (displayName: string) => {
    const existing = currentValue
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);

    const alreadyPresent = existing.some(
      (item) => item.toLowerCase() === displayName.toLowerCase(),
    );
    const updated = alreadyPresent ? existing : [...existing, displayName];
    setValue('symptoms', updated.join(', '), { shouldValidate: true, shouldDirty: true });
    setShowSuggestions(false);
  };

  const applyAutocomplete = (displayName: string) => {
    const parts = currentValue.split(',');
    parts[parts.length - 1] = ` ${displayName}`;
    const cleaned = parts
      .map((p) => p.trim())
      .filter(Boolean)
      .join(', ');
    setValue('symptoms', `${cleaned}, `, { shouldValidate: true, shouldDirty: true });
    setShowSuggestions(false);
  };

  const onValid = (values: SymptomFormValues) => {
    setShowSuggestions(false);
    onSubmitSymptoms(values.symptoms);
  };

  const describedBy = errors.symptoms ? 'symptoms-help symptoms-error' : 'symptoms-help';

  return (
    <form onSubmit={handleSubmit(onValid)} noValidate className="space-y-4">
      <div className="space-y-2">
        <label htmlFor="symptoms-input" className="block text-sm font-semibold">
          Describe your symptoms
        </label>
        <p id="symptoms-help" className="text-xs text-muted-foreground">
          Enter 2–5 symptoms separated by commas (for example: itching, skin rash, nodal skin
          eruptions).
        </p>

        <div className="relative">
          <input
            id="symptoms-input"
            type="text"
            autoComplete="off"
            aria-invalid={Boolean(errors.symptoms)}
            aria-describedby={describedBy}
            placeholder="e.g., high fever, cough, fatigue"
            className="min-h-[48px] w-full rounded-md border border-input bg-background px-3.5 py-2.5 text-base text-foreground placeholder:text-muted-foreground"
            {...register('symptoms', {
              onChange: () => setShowSuggestions(true),
            })}
          />

          {showSuggestions && suggestions.length > 0 && (
            <ul
              role="listbox"
              aria-label="Symptom suggestions"
              className="absolute z-20 mt-1 max-h-52 w-full overflow-auto rounded-md border bg-card p-1 shadow-md"
            >
              {suggestions.map((item) => (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => applyAutocomplete(item.display_name)}
                    className="w-full rounded px-3 py-2 text-left text-sm hover:bg-secondary"
                  >
                    {item.display_name}
                  </button>
                </li>
              ))}
            </ul>
          )}
        </div>

        <div aria-live="polite" className="min-h-[20px]">
          {errors.symptoms && (
            <p id="symptoms-error" className="text-sm font-medium text-destructive">
              {errors.symptoms.message}
            </p>
          )}
        </div>
      </div>

      <SymptomChips currentInput={currentValue} onSelectSymptom={appendSymptom} />

      <div className="flex flex-wrap items-center gap-3 pt-1">
        <Button type="submit" size="lg" disabled={isLoading}>
          {isLoading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
              Checking symptoms…
            </>
          ) : (
            <>
              <Search className="h-4 w-4" aria-hidden="true" />
              Check symptoms
            </>
          )}
        </Button>
      </div>
    </form>
  );
}
