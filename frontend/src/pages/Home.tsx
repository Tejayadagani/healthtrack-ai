import * as React from 'react';
import { useNavigate } from 'react-router-dom';
import { ApiClientError } from '@/api/client';
import type { PredictResponse } from '@/api/types';
import { DisclaimerBanner } from '@/components/DisclaimerBanner';
import { ErrorAlert } from '@/components/ErrorAlert';
import { SymptomForm } from '@/components/SymptomForm';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { usePredict } from '@/hooks/usePredict';
import { useSymptoms } from '@/hooks/useSymptoms';

export interface StoredPredictionState {
  result: PredictResponse;
  symptomsInput: string;
}

interface HomeProps {
  onPredictionComplete: (data: StoredPredictionState) => void;
}

export function Home({ onPredictionComplete }: HomeProps) {
  const navigate = useNavigate();
  const { data: symptoms = [] } = useSymptoms();
  const predictMutation = usePredict();
  const [lastSubmitted, setLastSubmitted] = React.useState('');

  React.useEffect(() => {
    document.title = 'Symptom Checker | HealthTrack AI';
  }, []);

  const runPrediction = (input: string) => {
    setLastSubmitted(input);
    predictMutation.mutate(input, {
      onSuccess: (result) => {
        const state: StoredPredictionState = { result, symptomsInput: input };
        onPredictionComplete(state);
        navigate('/results', { state });
      },
    });
  };

  return (
    <div>
      <DisclaimerBanner />

      <Card>
        <CardHeader>
          <h1 className="text-2xl font-bold tracking-tight">Patient Symptom Checker</h1>
          <CardDescription>
            Enter the symptoms you are experiencing to see possible matching conditions before your
            doctor visit.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <SymptomForm
            availableSymptoms={symptoms}
            isLoading={predictMutation.isPending}
            onSubmitSymptoms={runPrediction}
          />
        </CardContent>
      </Card>

      {predictMutation.isError && (
        <ErrorAlert
          message={predictMutation.error.message}
          hint={
            predictMutation.error instanceof ApiClientError ? predictMutation.error.hint : undefined
          }
          onRetry={() => {
            if (lastSubmitted) {
              runPrediction(lastSubmitted);
            } else {
              predictMutation.reset();
            }
          }}
        />
      )}

      {predictMutation.isPending && (
        <section aria-label="Loading predictions" className="mt-6 space-y-3">
          <CardTitle className="text-base text-muted-foreground">Analyzing symptoms…</CardTitle>
          {[0, 1, 2].map((idx) => (
            <Card key={idx} className="p-5">
              <div className="space-y-3">
                <div className="flex items-center justify-between">
                  <Skeleton className="h-5 w-44" />
                  <Skeleton className="h-5 w-14" />
                </div>
                <Skeleton className="h-2.5 w-full" />
                <div className="flex gap-2">
                  <Skeleton className="h-5 w-24" />
                  <Skeleton className="h-5 w-20" />
                </div>
              </div>
            </Card>
          ))}
        </section>
      )}
    </div>
  );
}
