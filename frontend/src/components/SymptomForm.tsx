import * as React from 'react';
import { zodResolver } from '@hookform/resolvers/zod';
import { Loader2, Search } from 'lucide-react';
import { useForm } from 'react-hook-form';
import type { SymptomItem } from '@/api/types';
import { SymptomChips } from '@/components/SymptomChips';
import { Button } from '@/components/ui/button';
import { cn } from '@/lib/utils';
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

  const baseId = React.useId();
  const inputId = `${baseId}-symptoms-input`;
  const helpId = `${baseId}-symptoms-help`;
  const errorId = `${baseId}-symptoms-error`;
  const listboxId = `${baseId}-symptoms-listbox`;
  const getOptionId = (index: number) => `${baseId}-symptom-option-${index}`;

  const currentValue = watch('symptoms') ?? '';
  const [showSuggestions, setShowSuggestions] = React.useState(false);
  const [activeIndex, setActiveIndex] = React.useState(-1);

  const activeSegment = React.useMemo(() => {
    const segments = currentValue.split(',');
    return (segments[segments.length - 1] ?? '').trim().toLowerCase();
  }, [currentValue]);

  const suggestions = React.useMemo(() => {
    if (!activeSegment || activeSegment.length < 2) return [];
    const existingPrefix = currentValue
      .split(',')
      .slice(0, -1)
      .map((s) => s.trim().toLowerCase())
      .filter(Boolean);

    return availableSymptoms
      .filter(
        (item) =>
          item.display_name.toLowerCase().includes(activeSegment) &&
          !existingPrefix.includes(item.display_name.toLowerCase()),
      )
      .slice(0, 6);
  }, [activeSegment, availableSymptoms, currentValue]);

  const isOpen = showSuggestions && suggestions.length > 0;

  React.useEffect(() => {
    setActiveIndex(-1);
  }, [activeSegment, suggestions.length]);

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
    setActiveIndex(-1);
  };

  const applyAutocomplete = (displayName: string) => {
    const prefix = currentValue
      .split(',')
      .slice(0, -1)
      .map((p) => p.trim())
      .filter(Boolean);
    const alreadyPresent = prefix.some((item) => item.toLowerCase() === displayName.toLowerCase());
    const cleaned = alreadyPresent ? prefix : [...prefix, displayName];
    setValue('symptoms', `${cleaned.join(', ')}, `, { shouldValidate: true, shouldDirty: true });
    setShowSuggestions(false);
    setActiveIndex(-1);
  };

  const onValid = (values: SymptomFormValues) => {
    setShowSuggestions(false);
    setActiveIndex(-1);
    onSubmitSymptoms(values.symptoms);
  };

  const handleInputKeyDown = (event: React.KeyboardEvent<HTMLInputElement>) => {
    if (event.nativeEvent.isComposing) return;

    if (event.key === 'ArrowDown') {
      if (suggestions.length === 0) return;
      event.preventDefault();
      if (!isOpen) {
        setShowSuggestions(true);
        setActiveIndex(0);
      } else {
        setActiveIndex((prev) => (prev + 1) % suggestions.length);
      }
      return;
    }

    if (event.key === 'ArrowUp') {
      if (!isOpen) return;
      event.preventDefault();
      setActiveIndex((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
      return;
    }

    if (event.key === 'Enter') {
      if (isOpen && activeIndex >= 0 && suggestions[activeIndex]) {
        event.preventDefault();
        applyAutocomplete(suggestions[activeIndex].display_name);
      }
      return;
    }

    if (event.key === 'Escape') {
      if (isOpen) {
        event.preventDefault();
        setShowSuggestions(false);
        setActiveIndex(-1);
      }
      return;
    }

    if (event.key === 'Tab') {
      setShowSuggestions(false);
      setActiveIndex(-1);
    }
  };

  const symptomsField = register('symptoms', {
    onChange: () => {
      setShowSuggestions(true);
      setActiveIndex(-1);
    },
    onBlur: () => {
      setShowSuggestions(false);
      setActiveIndex(-1);
    },
  });

  const describedBy = errors.symptoms ? `${helpId} ${errorId}` : helpId;
  const activeOptionId =
    isOpen && activeIndex >= 0 && activeIndex < suggestions.length
      ? getOptionId(activeIndex)
      : undefined;

  return (
    <form onSubmit={handleSubmit(onValid)} noValidate className="space-y-4">
      <div className="space-y-2">
        <label htmlFor={inputId} className="block text-sm font-semibold">
          Describe your symptoms
        </label>
        <p id={helpId} className="text-xs text-muted-foreground">
          Enter 2–5 symptoms separated by commas (for example: itching, skin rash, nodal skin
          eruptions). Use arrow keys to browse autocomplete suggestions.
        </p>

        <div className="relative">
          <input
            id={inputId}
            type="text"
            role="combobox"
            autoComplete="off"
            aria-autocomplete="list"
            aria-expanded={isOpen}
            aria-controls={isOpen ? listboxId : undefined}
            aria-activedescendant={activeOptionId}
            aria-invalid={Boolean(errors.symptoms)}
            aria-describedby={describedBy}
            placeholder="e.g., high fever, cough, fatigue"
            className="min-h-[48px] w-full rounded-md border border-input bg-background px-3.5 py-2.5 text-base text-foreground placeholder:text-muted-foreground"
            onKeyDown={handleInputKeyDown}
            {...symptomsField}
          />

          {isOpen && (
            <ul
              id={listboxId}
              role="listbox"
              aria-label="Symptom suggestions"
              className="absolute z-20 mt-1 max-h-56 w-full overflow-auto rounded-md border bg-card p-1 shadow-md"
            >
              {suggestions.map((item, idx) => {
                const isActive = idx === activeIndex;
                return (
                  <li
                    key={item.id}
                    id={getOptionId(idx)}
                    role="option"
                    aria-selected={isActive}
                    onMouseDown={(event) => event.preventDefault()}
                    onClick={() => applyAutocomplete(item.display_name)}
                    className={cn(
                      'min-h-[40px] cursor-pointer rounded px-3 py-2 text-left text-sm transition-colors',
                      isActive
                        ? 'bg-primary text-primary-foreground'
                        : 'text-foreground hover:bg-secondary',
                    )}
                  >
                    {item.display_name}
                  </li>
                );
              })}
            </ul>
          )}
        </div>

        <div aria-live="polite" className="min-h-[20px]">
          {errors.symptoms && (
            <p id={errorId} className="text-sm font-medium text-destructive">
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
