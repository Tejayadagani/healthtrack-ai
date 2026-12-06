import * as React from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { Activity } from 'lucide-react';
import { BrowserRouter, Link, NavLink, Route, Routes } from 'react-router-dom';
import { ToastProvider } from '@/components/ui/toast';
import { ApiClientError } from '@/api/client';
import { Home, type StoredPredictionState } from '@/pages/Home';
import { Results } from '@/pages/Results';
import { Saved } from '@/pages/Saved';

const STORAGE_KEY = 'healthtrack_latest_prediction';

function loadStoredPrediction(): StoredPredictionState | null {
  try {
    const raw = sessionStorage.getItem(STORAGE_KEY);
    return raw ? (JSON.parse(raw) as StoredPredictionState) : null;
  } catch {
    return null;
  }
}

export function AppRoutes() {
  const [latestPrediction, setLatestPrediction] = React.useState<StoredPredictionState | null>(() =>
    loadStoredPrediction(),
  );

  const handlePredictionComplete = React.useCallback((data: StoredPredictionState) => {
    setLatestPrediction(data);
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(data));
    } catch {
      // Ignore storage quota errors.
    }
  }, []);

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b bg-card">
        <div className="mx-auto flex max-w-3xl items-center justify-between px-4 py-3.5">
          <Link to="/" className="flex items-center gap-2 text-lg font-bold tracking-tight">
            <Activity className="h-5 w-5 text-primary" aria-hidden="true" />
            <span>HealthTrack AI</span>
          </Link>
          <nav aria-label="Primary" className="flex items-center gap-4 text-sm font-medium">
            <NavLink
              to="/"
              end
              className={({ isActive }) =>
                isActive
                  ? 'text-primary underline underline-offset-4'
                  : 'text-muted-foreground hover:text-foreground'
              }
            >
              Checker
            </NavLink>
            <NavLink
              to="/saved"
              className={({ isActive }) =>
                isActive
                  ? 'text-primary underline underline-offset-4'
                  : 'text-muted-foreground hover:text-foreground'
              }
            >
              Saved
            </NavLink>
          </nav>
        </div>
      </header>

      <main className="mx-auto w-full max-w-3xl flex-1 px-4 py-6 sm:py-8">
        <Routes>
          <Route path="/" element={<Home onPredictionComplete={handlePredictionComplete} />} />
          <Route
            path="/results"
            element={
              <Results
                latestPrediction={latestPrediction}
                onPredictionComplete={handlePredictionComplete}
              />
            }
          />
          <Route path="/saved" element={<Saved />} />
        </Routes>
      </main>

      <footer className="border-t bg-card py-4 text-center text-xs text-muted-foreground">
        HealthTrack AI — Educational symptom matching prototype. Not medical advice.
      </footer>
    </div>
  );
}

export function App() {
  const [queryClient] = React.useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            retry: (failureCount, error) => {
              if (error instanceof ApiClientError && error.status >= 400 && error.status < 500) {
                return false;
              }
              return failureCount < 1;
            },
          },
          mutations: { retry: false },
        },
      }),
  );

  return (
    <QueryClientProvider client={queryClient}>
      <ToastProvider>
        <BrowserRouter>
          <AppRoutes />
        </BrowserRouter>
      </ToastProvider>
    </QueryClientProvider>
  );
}

export default App;
