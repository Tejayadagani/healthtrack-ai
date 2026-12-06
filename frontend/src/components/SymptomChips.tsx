import { Plus, Check } from 'lucide-react';
import { cn } from '@/lib/utils';

const COMMON_SYMPTOMS = [
  'Itching',
  'Skin rash',
  'Nodal skin eruptions',
  'High fever',
  'Cough',
  'Fatigue',
  'Headache',
  'Vomiting',
  'Chest pain',
  'Breathlessness',
];

interface SymptomChipsProps {
  currentInput: string;
  onSelectSymptom: (symptom: string) => void;
  symptomsList?: string[];
}

export function SymptomChips({
  currentInput,
  onSelectSymptom,
  symptomsList = COMMON_SYMPTOMS,
}: SymptomChipsProps) {
  const existingTokens = currentInput
    .split(',')
    .map((part) => part.trim().toLowerCase())
    .filter(Boolean);

  return (
    <div className="space-y-2">
      <p className="text-xs font-medium text-muted-foreground">Quick-add common symptoms</p>
      <div className="flex flex-wrap gap-2">
        {symptomsList.map((symptom) => {
          const isSelected = existingTokens.includes(symptom.toLowerCase());
          return (
            <button
              key={symptom}
              type="button"
              aria-pressed={isSelected}
              onClick={() => onSelectSymptom(symptom)}
              className={cn(
                'inline-flex min-h-[34px] items-center gap-1.5 rounded-full border px-3 py-1 text-xs font-medium transition-colors',
                isSelected
                  ? 'border-primary bg-primary text-primary-foreground'
                  : 'border-border bg-card text-foreground hover:bg-secondary',
              )}
            >
              {isSelected ? (
                <Check className="h-3.5 w-3.5" aria-hidden="true" />
              ) : (
                <Plus className="h-3.5 w-3.5" aria-hidden="true" />
              )}
              {symptom}
            </button>
          );
        })}
      </div>
    </div>
  );
}
