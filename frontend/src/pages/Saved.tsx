import * as React from 'react';
import { Trash2, BookmarkX, ArrowLeft } from 'lucide-react';
import { Link } from 'react-router-dom';
import { DisclaimerBanner } from '@/components/DisclaimerBanner';
import { ErrorAlert } from '@/components/ErrorAlert';
import { Badge } from '@/components/ui/badge';
import { Button } from '@/components/ui/button';
import { Card, CardContent, CardHeader, CardTitle } from '@/components/ui/card';
import { Skeleton } from '@/components/ui/skeleton';
import { useToast } from '@/components/ui/toast';
import { useDeleteSavedResult, useSavedResults } from '@/hooks/useSavedResults';

export function Saved() {
  const { data: results = [], isLoading, isError, error, refetch } = useSavedResults();
  const deleteMutation = useDeleteSavedResult();
  const { showToast } = useToast();

  React.useEffect(() => {
    document.title = 'Saved Results | HealthTrack AI';
  }, []);

  const handleDelete = (id: number) => {
    deleteMutation.mutate(id, {
      onSuccess: () => {
        showToast({ title: 'Saved result deleted' });
      },
      onError: (err) => {
        showToast({
          title: 'Failed to delete result',
          description: err.message,
          variant: 'destructive',
        });
      },
    });
  };

  return (
    <div className="space-y-6">
      <DisclaimerBanner />

      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold tracking-tight">Saved Results</h1>
          <p className="text-sm text-muted-foreground">
            Review or remove symptom checks you saved to share with your doctor.
          </p>
        </div>
        <Link
          to="/"
          className="inline-flex min-h-[40px] items-center gap-2 rounded-md border border-border bg-card px-4 py-2 text-sm font-medium hover:bg-secondary"
        >
          <ArrowLeft className="h-4 w-4" aria-hidden="true" />
          Back to checker
        </Link>
      </div>

      {isLoading && (
        <div className="space-y-3">
          {[0, 1].map((idx) => (
            <Card key={idx} className="p-5">
              <Skeleton className="h-5 w-1/2" />
              <Skeleton className="mt-3 h-4 w-3/4" />
            </Card>
          ))}
        </div>
      )}

      {isError && <ErrorAlert message={error.message} onRetry={() => void refetch()} />}

      {!isLoading && !isError && results.length === 0 && (
        <Card className="p-8 text-center">
          <BookmarkX className="mx-auto h-10 w-10 text-muted-foreground" aria-hidden="true" />
          <h2 className="mt-3 text-lg font-semibold">No saved results yet</h2>
          <p className="mt-1 text-sm text-muted-foreground">
            Run a symptom check and click &ldquo;Save results&rdquo; to keep a record here.
          </p>
          <div className="mt-4">
            <Link
              to="/"
              className="inline-flex min-h-[40px] items-center rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground"
            >
              Check symptoms
            </Link>
          </div>
        </Card>
      )}

      <div className="space-y-4">
        {results.map((item) => (
          <Card key={item.id}>
            <CardHeader className="pb-3">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div>
                  <CardTitle className="text-base">{item.symptoms_input}</CardTitle>
                  <p className="mt-1 text-xs text-muted-foreground">
                    Saved {new Date(item.created_at).toLocaleString()}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  {item.urgent && <Badge variant="destructive">Urgent symptoms</Badge>}
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    disabled={deleteMutation.isPending}
                    onClick={() => handleDelete(item.id)}
                    aria-label={`Delete saved result ${item.symptoms_input}`}
                  >
                    <Trash2 className="h-4 w-4" aria-hidden="true" />
                    Delete
                  </Button>
                </div>
              </div>
            </CardHeader>
            <CardContent>
              <ul className="space-y-1.5 text-sm">
                {item.conditions.slice(0, 3).map((cond) => (
                  <li key={cond.name} className="flex items-center justify-between">
                    <span>{cond.name}</span>
                    <span className="font-medium tabular-nums">
                      {(cond.confidence * 100).toFixed(1)}%
                    </span>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        ))}
      </div>
    </div>
  );
}
