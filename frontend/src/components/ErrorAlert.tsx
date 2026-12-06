import { AlertCircle, RotateCcw } from 'lucide-react';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';

interface ErrorAlertProps {
  message: string;
  hint?: string;
  onRetry?: () => void;
}

export function ErrorAlert({ message, hint, onRetry }: ErrorAlertProps) {
  return (
    <Alert variant="destructive" role="alert" aria-live="assertive" className="my-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-start gap-3">
          <AlertCircle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
          <div>
            <AlertTitle>Something went wrong</AlertTitle>
            <AlertDescription>
              <p>{message}</p>
              {hint && <p className="mt-1 text-xs opacity-90">{hint}</p>}
            </AlertDescription>
          </div>
        </div>
        {onRetry && (
          <Button variant="outline" size="sm" onClick={onRetry} className="shrink-0">
            <RotateCcw className="h-4 w-4" aria-hidden="true" />
            Try again
          </Button>
        )}
      </div>
    </Alert>
  );
}
