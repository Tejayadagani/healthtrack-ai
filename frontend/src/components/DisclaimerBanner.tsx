import { ShieldAlert } from 'lucide-react';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';

export function DisclaimerBanner() {
  return (
    <Alert variant="info" className="mb-6">
      <div className="flex items-start gap-3">
        <ShieldAlert className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
        <div>
          <AlertTitle>Educational Tool — Not Medical Advice</AlertTitle>
          <AlertDescription>
            HealthTrack AI is trained on an educational symptom-disease dataset for informational
            symptom matching only. Confidence scores are not clinically validated probabilities, do
            not provide a confirmed diagnosis or treatment plan, and cannot rule out medical
            emergencies. Always consult a qualified healthcare professional.
          </AlertDescription>
        </div>
      </div>
    </Alert>
  );
}
