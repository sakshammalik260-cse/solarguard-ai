import { useCallback, useEffect, useState } from 'react';
import { MotionConfig, motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Database,
  RefreshCw,
  Server,
  Sun,
} from 'lucide-react';
import { fetchBackendHealth } from './services/health';
import type { HealthResponse } from './types/health';

type ConnectionState =
  | { status: 'loading' }
  | { status: 'connected'; data: HealthResponse }
  | { status: 'error'; message: string };

function formatUtcTimestamp(isoString: string): string {
  const parsed = new Date(isoString);
  if (Number.isNaN(parsed.getTime())) {
    return isoString;
  }
  return `${parsed.toISOString().replace('T', ' ').slice(0, 19)} UTC`;
}

export function App() {
  const [connection, setConnection] = useState<ConnectionState>({ status: 'loading' });

  const handleRefresh = useCallback(async () => {
    setConnection({ status: 'loading' });
    try {
      const data = await fetchBackendHealth();
      setConnection({ status: 'connected', data });
    } catch (err) {
      const message =
        err instanceof Error ? err.message : 'Unable to reach the FastAPI backend service.';
      setConnection({ status: 'error', message });
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    fetchBackendHealth(controller.signal)
      .then((data) => {
        setConnection({ status: 'connected', data });
      })
      .catch((err: unknown) => {
        if (err instanceof DOMException && err.name === 'AbortError') {
          return;
        }
        const message =
          err instanceof Error ? err.message : 'Unable to reach the FastAPI backend service.';
        setConnection({ status: 'error', message });
      });
    return () => controller.abort();
  }, []);

  return (
    <MotionConfig reducedMotion="user">
      <div className="min-h-screen bg-bg-primary text-text-primary flex flex-col">
        <header className="border-b border-slate-800/80 bg-bg-secondary/90">
          <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-4 px-6 py-4">
            <div className="flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-lg border border-solar-amber/30 bg-solar-amber/10 text-solar-amber">
                <Sun className="h-5 w-5" aria-hidden="true" />
              </div>
              <div>
                <p className="text-base font-semibold tracking-tight text-text-primary">
                  SolarGuard AI
                </p>
                <p className="text-xs text-text-secondary">
                  Solar Intelligence Command Center
                </p>
              </div>
            </div>

            <span className="status-badge inline-flex items-center gap-2 rounded-full border border-slate-700 bg-bg-card px-3 py-1 text-xs font-medium text-text-secondary">
              <Activity className="h-3.5 w-3.5 text-solar-amber" aria-hidden="true" />
              Phase 1: Foundation &amp; Connectivity
            </span>
          </div>
        </header>

        <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">
          <motion.section
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.25 }}
            className="space-y-8"
          >
            <div className="space-y-3">
              <h1 className="text-3xl font-semibold tracking-tight text-text-primary sm:text-4xl">
                Platform Foundation Ready
              </h1>
              <p className="max-w-2xl text-sm leading-relaxed text-text-secondary sm:text-base">
                Monorepo environment, FastAPI API contract, and Vite React TypeScript client are
                initialized. Solar plant analytics, regression models, and residual diagnostics will
                be built in subsequent phases using verified raw datasets only.
              </p>
            </div>

            <div className="grid gap-6 md:grid-cols-2">
              <section
                aria-labelledby="backend-status-heading"
                className="rounded-xl border border-slate-800 bg-bg-card p-6"
              >
                <div className="flex items-start justify-between gap-4">
                  <div className="flex items-center gap-3">
                    <Server className="h-5 w-5 text-solar-amber" aria-hidden="true" />
                    <h2
                      id="backend-status-heading"
                      className="text-lg font-medium text-text-primary"
                    >
                      Backend API Connectivity
                    </h2>
                  </div>

                  <button
                    type="button"
                    onClick={() => void handleRefresh()}
                    disabled={connection.status === 'loading'}
                    className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-slate-700 bg-bg-secondary px-3 py-1.5 text-xs font-medium text-text-primary transition hover:border-solar-amber/60 disabled:cursor-not-allowed disabled:opacity-60"
                  >
                    <RefreshCw
                      className={`h-3.5 w-3.5 ${
                        connection.status === 'loading' ? 'animate-spin' : ''
                      }`}
                      aria-hidden="true"
                    />
                    Refresh
                  </button>
                </div>

                <div className="mt-5" aria-live="polite">
                  {connection.status === 'loading' && (
                    <div className="flex items-center gap-3 rounded-lg border border-slate-800 bg-bg-secondary p-4 text-sm text-text-secondary">
                      <RefreshCw
                        className="h-4 w-4 animate-spin text-solar-amber"
                        aria-hidden="true"
                      />
                      <span>Checking GET /api/v1/health…</span>
                    </div>
                  )}

                  {connection.status === 'connected' && (
                    <div className="space-y-4">
                      <div className="status-badge flex items-center gap-3 rounded-lg border border-perf-green/35 bg-perf-green/10 p-4 text-sm text-perf-green">
                        <CheckCircle2 className="h-5 w-5 shrink-0" aria-hidden="true" />
                        <div>
                          <p className="font-medium">Connected to {connection.data.service}</p>
                          <p className="text-xs text-text-secondary">
                            Verified live response from /api/v1/health
                          </p>
                        </div>
                      </div>

                      <dl className="grid grid-cols-2 gap-3 text-sm">
                        <div className="rounded-lg bg-bg-secondary p-3">
                          <dt className="text-xs text-text-secondary">API Status</dt>
                          <dd className="mt-1 font-mono font-medium uppercase text-perf-green">
                            {connection.data.status}
                          </dd>
                        </div>
                        <div className="rounded-lg bg-bg-secondary p-3">
                          <dt className="text-xs text-text-secondary">Version</dt>
                          <dd className="mt-1 font-mono font-medium text-text-primary">
                            {connection.data.version}
                          </dd>
                        </div>
                        <div className="rounded-lg bg-bg-secondary p-3">
                          <dt className="text-xs text-text-secondary">Environment</dt>
                          <dd className="mt-1 font-mono font-medium text-text-primary">
                            {connection.data.environment}
                          </dd>
                        </div>
                        <div className="rounded-lg bg-bg-secondary p-3">
                          <dt className="text-xs text-text-secondary">Server Time</dt>
                          <dd className="mt-1 font-mono text-xs font-medium text-text-primary">
                            {formatUtcTimestamp(connection.data.timestamp_utc)}
                          </dd>
                        </div>
                      </dl>
                    </div>
                  )}

                  {connection.status === 'error' && (
                    <div
                      role="alert"
                      className="status-badge flex items-start gap-3 rounded-lg border border-alert-red/40 bg-alert-red/10 p-4 text-sm text-alert-red"
                    >
                      <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0" aria-hidden="true" />
                      <div>
                        <p className="font-medium">Backend unreachable</p>
                        <p className="mt-1 text-xs text-text-secondary">{connection.message}</p>
                        <p className="mt-2 text-xs text-text-secondary">
                          Start the FastAPI server on 127.0.0.1:8000 and click Refresh.
                        </p>
                      </div>
                    </div>
                  )}
                </div>
              </section>

              <section
                aria-labelledby="phase-scope-heading"
                className="rounded-xl border border-slate-800 bg-bg-card p-6"
              >
                <div className="flex items-center gap-3">
                  <Database className="h-5 w-5 text-solar-amber" aria-hidden="true" />
                  <h2 id="phase-scope-heading" className="text-lg font-medium text-text-primary">
                    Phase 1 Scope &amp; Guardrails
                  </h2>
                </div>

                <ul className="mt-5 space-y-3 text-sm text-text-secondary">
                  <li className="flex items-start gap-2.5">
                    <span
                      className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-perf-green"
                      aria-hidden="true"
                    />
                    <span>
                      Raw Kaggle solar generation &amp; weather CSV files remain unmodified under{' '}
                      <code className="font-mono text-xs text-text-primary">data/raw/</code>.
                    </span>
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span
                      className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-solar-amber"
                      aria-hidden="true"
                    />
                    <span>
                      Linear regression modeling and dataset preprocessing are scheduled for Phases
                      2–3.
                    </span>
                  </li>
                  <li className="flex items-start gap-2.5">
                    <span
                      className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-slate-400"
                      aria-hidden="true"
                    />
                    <span>
                      No fabricated generation metrics or mock KPI charts are displayed before real
                      data evaluation.
                    </span>
                  </li>
                </ul>
              </section>
            </div>
          </motion.section>
        </main>

        <footer className="border-t border-slate-800/80 bg-bg-secondary/60">
          <div className="mx-auto flex max-w-5xl flex-wrap items-center justify-between gap-2 px-6 py-4 text-xs text-text-secondary">
            <span>SolarGuard AI • Linear Regression Renewable Energy Analytics</span>
            <span>Phase 1 Initialization</span>
          </div>
        </footer>
      </div>
    </MotionConfig>
  );
}

export default App;
