import * as React from 'react';
import { ArrowLeft, Bookmark, BookmarkCheck, Info, RefreshCw } from 'lucide-react';
import { Link, useLocation, useNavigate } from 'react-router-dom';
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { ApiClientError } from '@/api/client';
import { ConditionCard } from '@/components/ConditionCard';
import { DisclaimerBanner } from '@/components/DisclaimerBanner';
import { ErrorAlert } from '@/components/ErrorAlert';
import { UrgentBanner } from '@/components/UrgentBanner';
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { useToast } from '@/components/ui/toast';
import { usePredict } from '@/hooks/usePredict';
import { useSavedResults, useSaveResult } from '@/hooks/useSavedResults';
import type { StoredPredictionState } from '@/pages/Home';

interface ResultsProps {
  latestPrediction: StoredPredictionState | null;
  onPredictionComplete?: (data: StoredPredictionState) => void;
}

export function Results({ latestPrediction, onPredictionComplete }: ResultsProps) {
  const location = useLocation();
  const navigate = useNavigate();
  const state = (location.state as StoredPredictionState | null) ?? latestPrediction;
  const { showToast } = useToast();

  const savedQuery = useSavedResults();
  const saveMutation = useSaveResult();
  const refreshMutation = usePredict();
  const saveInFlightRef = React.useRef(false);

  React.useEffect(() => {
    document.title = 'Prediction Results | HealthTrack AI';
  }, []);

  React.useEffect(() => {
    saveInFlightRef.current = false;
    saveMutation.reset();
    // Reset transient save/conflict error banner when displayed prediction changes.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [state?.symptomsInput, state?.result.model_version]);

  if (!state) {
    return (
      <div>
        <DisclaimerBanner />
        <Card className="p-6 text-center">
          <h1 className="text-xl font-bold">No symptom results yet</h1>
          <p className="mt-2 text-sm text-muted-foreground">
            Enter your symptoms on the home page to view possible matching conditions.
          </p>
          <div className="mt-4">
            <Link
              to="/"
              className="inline-flex min-h-[40px] items-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
            >
              <ArrowLeft className="h-4 w-4" aria-hidden="true" />
              Go to symptom checker
            </Link>
          </div>
        </Card>
      </div>
    );
  }

  const { result, symptomsInput } = state;
  const normalizedSymptoms = symptomsInput.trim();
  const matchingFromServer = savedQuery.data?.find(
    (item) =>
      item.symptoms_input.trim() === normalizedSymptoms &&
      (!result.model_version || item.model_version === result.model_version),
  );
  const matchingFromMutation =
    !savedQuery.isSuccess &&
    saveMutation.data &&
    saveMutation.data.symptoms_input.trim() === normalizedSymptoms &&
    (!result.model_version || saveMutation.data.model_version === result.model_version)
      ? saveMutation.data
      : undefined;

  const persistedRecord = matchingFromServer ?? matchingFromMutation;
  const isSaved = Boolean(persistedRecord);
  const isModelConflict =
    saveMutation.error instanceof ApiClientError && saveMutation.error.status === 409;

  const chartData = result.conditions.map((c) => ({
    name: c.name,
    percentage: Number((c.confidence * 100).toFixed(1)),
  }));

  const handleSave = () => {
    if (isSaved || saveMutation.isPending || saveInFlightRef.current || isModelConflict) {
      return;
    }
    saveInFlightRef.current = true;
    saveMutation.mutate(
      {
        symptoms_input: normalizedSymptoms,
        model_version: result.model_version,
      },
      {
        onSuccess: () => {
          showToast({
            title: 'Results saved',
            description: 'You can review this check anytime on the Saved page.',
          });
        },
        onError: (err) => {
          showToast({
            title: 'Could not save results',
            description: err.message,
            variant: 'destructive',
          });
        },
        onSettled: () => {
          saveInFlightRef.current = false;
        },
      },
    );
  };

  const handleRefreshPredictions = () => {
    if (refreshMutation.isPending) return;
    refreshMutation.mutate(normalizedSymptoms, {
      onSuccess: (freshResult) => {
        const updatedState: StoredPredictionState = {
          result: freshResult,
          symptomsInput: normalizedSymptoms,
        };
        saveMutation.reset();
        onPredictionComplete?.(updatedState);
        navigate('/results', { replace: true, state: updatedState });
        showToast({
          title: 'Predictions refreshed',
          description: 'Updated with the latest symptom model.',
        });
      },
      onError: (err) => {
        showToast({
          title: 'Could not refresh predictions',
          description: err.message,
          variant: 'destructive',
        });
      },
    });
  };

  return (
    <div className="space-y-6">
      <DisclaimerBanner />

      {result.urgent && <UrgentBanner />}

      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Possible Conditions</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Entered symptoms: <span className="font-medium text-foreground">{symptomsInput}</span>
          </p>
          <p className="mt-0.5 text-xs text-muted-foreground">
            Learning-dataset similarity scores only — not a medical diagnosis or emergency
            clearance.
          </p>
          <p aria-live="polite" className="mt-1 text-xs text-muted-foreground">
            {isSaved
              ? 'Saved to your current session (duplicate saves of the same check are prevented).'
              : 'Save this check to review later in your current session.'}
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <Button
            type="button"
            variant={isSaved ? 'secondary' : 'default'}
            disabled={isSaved || saveMutation.isPending || isModelConflict}
            onClick={handleSave}
          >
            {isSaved ? (
              <>
                <BookmarkCheck className="h-4 w-4" aria-hidden="true" />
                Saved
              </>
            ) : (
              <>
                <Bookmark className="h-4 w-4" aria-hidden="true" />
                {saveMutation.isPending ? 'Saving…' : 'Save results'}
              </>
            )}
          </Button>
          <Link
            to="/"
            className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-border bg-card px-4 py-2 text-sm font-medium hover:bg-secondary"
          >
            <ArrowLeft className="h-4 w-4" aria-hidden="true" />
            New check
          </Link>
        </div>
      </div>

      {saveMutation.isError && (
        <div className="space-y-2">
          <ErrorAlert
            message={saveMutation.error.message}
            hint={
              saveMutation.error instanceof ApiClientError ? saveMutation.error.hint : undefined
            }
          />
          {isModelConflict && (
            <div className="flex flex-wrap items-center gap-3 rounded-md border border-border bg-card p-3">
              <p className="text-sm text-muted-foreground">
                Refresh these symptoms against the active model before saving.
              </p>
              <Button
                type="button"
                variant="outline"
                size="sm"
                disabled={refreshMutation.isPending}
                onClick={handleRefreshPredictions}
              >
                <RefreshCw
                  className={`h-4 w-4 ${refreshMutation.isPending ? 'animate-spin' : ''}`}
                  aria-hidden="true"
                />
                {refreshMutation.isPending ? 'Refreshing…' : 'Refresh predictions'}
              </Button>
            </div>
          )}
        </div>
      )}

      {refreshMutation.isError && <ErrorAlert message={refreshMutation.error.message} />}

      {((result.negated && result.negated.length > 0) ||
        (result.ambiguous && result.ambiguous.length > 0) ||
        result.unrecognised.length > 0) && (
        <Alert variant="warning">
          <div className="flex items-start gap-3">
            <Info className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
            <div>
              <AlertTitle>Symptom parsing notes</AlertTitle>
              <AlertDescription className="space-y-1">
                {result.negated && result.negated.length > 0 && (
                  <p>Excluded negated terms: {result.negated.join(', ')}.</p>
                )}
                {result.ambiguous && result.ambiguous.length > 0 && (
                  <p>
                    Needs clarification (excluded from prediction): {result.ambiguous.join(', ')}.
                  </p>
                )}
                {result.unrecognised.length > 0 && (
                  <p>Ignored unrecognised terms: {result.unrecognised.join(', ')}.</p>
                )}
              </AlertDescription>
            </div>
          </div>
        </Alert>
      )}

      <Card>
        <CardHeader>
          <CardTitle className="text-base">Confidence Overview (%)</CardTitle>
        </CardHeader>
        <CardContent>
          <div className="h-56 w-full min-w-0" aria-label="Confidence comparison bar chart">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} layout="vertical" margin={{ left: 8, right: 20 }}>
                <XAxis type="number" domain={[0, 100]} unit="%" />
                <YAxis type="category" dataKey="name" width={125} tick={{ fontSize: 12 }} />
                <Tooltip formatter={(val: number) => `${val}%`} />
                <Bar
                  dataKey="percentage"
                  fill="currentColor"
                  className="text-primary"
                  isAnimationActive={false}
                  radius={[0, 4, 4, 0]}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </CardContent>
      </Card>

      <div className="space-y-4">
        {result.conditions.map((condition, idx) => (
          <ConditionCard key={condition.name} condition={condition} rank={idx} />
        ))}
      </div>

      {result.ai_summary && (
        <Card>
          <CardHeader>
            <CardTitle className="text-base">Plain-Language Summary</CardTitle>
          </CardHeader>
          <CardContent className="space-y-3 text-sm">
            <p>{result.ai_summary.overview}</p>
            {result.ai_summary.questions_for_doctor.length > 0 && (
              <div>
                <p className="font-semibold">Questions to ask your doctor:</p>
                <ul className="mt-1 list-disc space-y-1 pl-5">
                  {result.ai_summary.questions_for_doctor.map((q) => (
                    <li key={q}>{q}</li>
                  ))}
                </ul>
              </div>
            )}
            <p className="text-xs text-muted-foreground">{result.ai_summary.disclaimer}</p>
          </CardContent>
        </Card>
      )}
    </div>
  );
}
