import { AlertTriangle } from 'lucide-react';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';

export function UrgentBanner() {
  return (
    <Alert variant="destructive" role="alert" aria-live="assertive" className="mb-6">
      <div className="flex items-start gap-3">
        <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
        <div>
          <AlertTitle>Seek urgent medical care</AlertTitle>
          <AlertDescription>
            One or more of your entered symptoms may indicate a medical emergency. Please contact
            emergency services or go to the nearest urgent care center right away.
          </AlertDescription>
        </div>
      </div>
    </Alert>
  );
}
