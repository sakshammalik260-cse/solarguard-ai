import type { ReactNode } from 'react'
import { AlertCircle, Database, RotateCcw } from 'lucide-react'
import { ApiError } from '../services/apiClient'
import type { Provenance, WithProvenance } from '../types/api'
import { number, plantTime } from '../lib/format'

export function Card({ title, eyebrow, action, children, className = '' }: { title?: string; eyebrow?: string; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={`card ${className}`}><div className="card-head"><div>{eyebrow && <p className="eyebrow">{eyebrow}</p>}{title && <h2>{title}</h2>}</div>{action}</div>{children}</section>
}
export function PageHeading({ eyebrow, title, description, children }: { eyebrow: string; title: string; description: string; children?: ReactNode }) {
  return <div className="page-heading"><div><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{description}</p></div>{children && <div className="heading-actions">{children}</div>}</div>
}
export function Stat({ label, value, note, accent = false }: { label: string; value: number | string | null | undefined; note?: string; accent?: boolean }) {
  return <div className={`stat ${accent ? 'stat-accent' : ''}`}><p>{label}</p><strong>{typeof value === 'number' ? number(value) : value ?? 'Unavailable'}</strong>{note && <small>{note}</small>}</div>
}
export function Loading({ label = 'Loading analytical data' }: { label?: string }) { return <div className="loading" role="status"><span className="skeleton"/><span>{label}…</span></div> }
export function ErrorState({ error, retry }: { error: Error; retry?: () => void }) {
  const api = error instanceof ApiError ? error : null
  return <div className="error-state" role="alert"><AlertCircle size={20}/><div><strong>{api?.status === 503 ? 'Analytical artifacts unavailable' : 'Unable to load this view'}</strong><p>{error.message}</p>{api?.requestId && <small>Request ID: {api.requestId}</small>}</div>{retry && <button className="button secondary" onClick={retry}><RotateCcw size={15}/> Retry</button>}</div>
}
export function Empty({ text = 'No observations match the selected filters.' }: { text?: string }) { return <div className="empty-state">{text}</div> }
export function ProvenancePanel({ provenance }: { provenance: Provenance }) { return <details className="provenance"><summary><Database size={15}/> Artifact provenance</summary><dl><div><dt>Snapshot</dt><dd>{provenance.snapshot_id}</dd></div><div><dt>Source</dt><dd>{provenance.analysis_partition.replaceAll('_', ' ')}</dd></div><div><dt>Model trained on</dt><dd>{provenance.model_training_partition ?? 'Not applicable'}</dd></div><div><dt>Models / policy</dt><dd>{provenance.model_version} / {provenance.policy_version}</dd></div></dl></details> }
// eslint-disable-next-line react-refresh/only-export-components
export function sameSnapshot(...items: (WithProvenance | undefined)[]) { const ids = items.filter((item): item is WithProvenance => !!item).map(item => item.artifact_provenance.snapshot_id); return new Set(ids).size <= 1 }
export function WindowNote({ start, end }: { start: string; end: string }) { return <span className="window-note">Historical validation · {plantTime(start)} – {plantTime(end)} exclusive · plant clock</span> }
export function Field({ label, children }: { label: string; children: ReactNode }) { return <label className="field"><span>{label}</span>{children}</label> }
