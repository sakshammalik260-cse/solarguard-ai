import { lazy, Suspense, useEffect, useState } from 'react'
import { MotionConfig, motion } from 'framer-motion'
import { Activity, BarChart3, Calculator, ChevronLeft, ChevronRight, Database, FlaskConical, Gauge, Leaf, Menu, PanelLeftClose, PanelLeftOpen, PanelsTopLeft, Search, Sun, Wallet, X } from 'lucide-react'
import { get } from './services/apiClient'
import { PUBLIC_DEMO } from './lib/format'
import { STATIC_DEMO } from './services/staticData'
import { useResource } from './hooks/useResource'
import type { Health, Readiness } from './types/api'
import { ErrorState, Loading } from './components/ui'

const Command = lazy(() => import('./pages/Command'))
const Plants = lazy(() => import('./pages/Plants'))
const Inverters = lazy(() => import('./pages/Inverters'))
const Monitoring = lazy(() => import('./pages/Monitoring'))
const Prediction = lazy(() => import('./pages/Prediction'))
const Simulator = lazy(() => import('./pages/Simulator'))
const Financial = lazy(() => import('./pages/Financial'))
const Mathematics = lazy(() => import('./pages/Mathematics'))
const Dataset = lazy(() => import('./pages/Dataset'))

const groups = [
  { label: 'OVERVIEW', links: [{ href: '/', text: 'Command Center', icon: PanelsTopLeft }, { href: '/plants', text: 'Plant Explorer', icon: Leaf }, { href: '/inverters', text: 'Inverter Explorer', icon: Search }] },
  { label: 'INTELLIGENCE', links: [{ href: '/monitoring', text: 'Performance Monitor', icon: Activity }, { href: '/prediction', text: 'Prediction Lab', icon: Gauge }, { href: '/simulator', text: 'What-If Simulator', icon: FlaskConical }, { href: '/financial', text: 'Financial Analytics', icon: Wallet }] },
  { label: 'RESEARCH', links: [{ href: '/mathematics', text: 'Mathematics Lab', icon: Calculator }, { href: '/dataset', text: 'Dataset Explorer', icon: Database }] },
]

// eslint-disable-next-line react-refresh/only-export-components
export function navigate(href: string) { window.history.pushState({}, '', href); window.dispatchEvent(new PopStateEvent('popstate')); window.scrollTo(0,0) }
export function Link({ href, children, className = '' }: { href: string; children: React.ReactNode; className?: string }) {
  return <a href={href} className={className} onClick={event => { if (!event.ctrlKey && !event.metaKey && !event.shiftKey && event.button === 0) { event.preventDefault(); navigate(href) } }}>{children}</a>
}
function usePath() { const [path, setPath] = useState(window.location.pathname); useEffect(() => { const sync = () => setPath(window.location.pathname); window.addEventListener('popstate', sync); return () => window.removeEventListener('popstate', sync) }, []); return path }

function Sidebar({ path, collapsed, onClose }: { path: string; collapsed: boolean; onClose: () => void }) {
  return <><Link href="/" className="brand" ><span className="brand-icon"><Sun size={23}/></span><span className="brand-text"><strong>SolarGuard <em>AI</em></strong><small>INTELLIGENCE PLATFORM</small></span></Link><div className="sidebar-divider"/>{groups.map(group => <nav key={group.label} aria-label={group.label} className="nav-group"><p>{group.label}</p>{group.links.map(({href,text,icon:Icon}) => <Link key={href} href={href} className={`nav-link ${path === href ? 'active' : ''}`}><Icon size={18} strokeWidth={1.8}/><span>{text}</span></Link>)}</nav>)}<div className="sidebar-bottom"><div className="sidebar-bottom-icon"><BarChart3 size={17}/></div><span>Historical analysis<br/><small>{PUBLIC_DEMO ? 'Fictional May-June 2020 data' : 'May-June 2020 dataset'}</small></span></div><button className="mobile-close icon-button" aria-label="Close navigation" onClick={onClose}><X size={20}/></button>{collapsed && <span className="sr-only">Navigation collapsed</span>}</>
}

function Status({ title, ok, detail, onClick }: { title: string; ok: boolean | null; detail: string; onClick: () => void }) { return <button type="button" className={`top-status ${ok === true ? 'good' : ok === false ? 'bad' : ''}`} title={`${detail} ? click to refresh`} aria-label={`Refresh ${title} status`} onClick={onClick}><i/>{title}<small>{detail}</small></button> }

export function App() {
  const path = usePath()
  const [collapsed, setCollapsed] = useState(false)
  const [drawer, setDrawer] = useState(false)
  const health = useResource('health', signal => get<Health>('/health', signal))
  const readiness = useResource('readiness', signal => get<Readiness>('/readiness', signal))
  // Navigation closes the mobile drawer after browser back/forward and link clicks.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(() => setDrawer(false), [path])
  useEffect(() => {
    if (!drawer) return
    const previous = document.activeElement as HTMLElement | null
    document.body.style.overflow = 'hidden'
    const panel = document.querySelector<HTMLElement>('.sidebar')
    const focusable = Array.from(panel?.querySelectorAll<HTMLElement>('a, button:not([disabled])') || [])
    panel?.querySelector<HTMLButtonElement>('.mobile-close')?.focus()
    const onKey = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setDrawer(false)
      if (event.key === 'Tab' && focusable.length) {
        const first = focusable[0], last = focusable[focusable.length - 1]
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last.focus() }
        else if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first.focus() }
      }
    }
    document.addEventListener('keydown', onKey)
    return () => { document.removeEventListener('keydown', onKey); document.body.style.overflow = ''; previous?.focus() }
  }, [drawer])
  const page = ({ '/': <Command/>, '/plants': <Plants/>, '/inverters': <Inverters/>, '/monitoring': <Monitoring/>, '/prediction': <Prediction/>, '/simulator': <Simulator/>, '/financial': <Financial/>, '/mathematics': <Mathematics/>, '/dataset': <Dataset/> } as Record<string, React.ReactNode>)[path]
  return <MotionConfig reducedMotion="user"><div className={`app-shell ${collapsed ? 'is-collapsed' : ''} ${PUBLIC_DEMO ? 'demo-edition' : ''}`}><aside className={`sidebar ${drawer ? 'drawer-open' : ''}`} role={drawer ? 'dialog' : undefined} aria-modal={drawer || undefined} aria-label="Main navigation"><Sidebar path={path} collapsed={collapsed} onClose={() => setDrawer(false)}/></aside>{drawer && <button className="drawer-backdrop" onClick={() => setDrawer(false)} aria-label="Close navigation"/>}<div className="app-body">{PUBLIC_DEMO && <div className="public-demo-banner" role="status"><span>PUBLIC DEMO — SYNTHETIC SOLAR DATA</span>{STATIC_DEMO && <small className="public-demo-note"> · Browser-local calculations (no live FastAPI backend)</small>}</div>}<header className="topbar"><div className="topbar-left"><button className="icon-button desktop-toggle" onClick={() => setCollapsed(value => !value)} aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}>{collapsed ? <PanelLeftOpen size={20}/> : <PanelLeftClose size={20}/>}</button><button className="icon-button mobile-toggle" onClick={() => setDrawer(true)} aria-label="Open navigation"><Menu size={21}/></button><div className="breadcrumb"><span>SOLARGUARD</span><ChevronRight size={15}/><strong>{groups.flatMap(group => group.links).find(link => link.href === path)?.text || 'Not found'}</strong></div></div><div className="topbar-right"><Status title={STATIC_DEMO ? "Mode" : "API"} onClick={health.retry} ok={health.status === 'ready' ? true : health.status === 'error' ? false : null} detail={health.status === 'ready' ? (STATIC_DEMO ? 'Browser demo' : `Connected · ${health.data.version}`) : health.status === 'error' ? 'Disconnected' : 'Checking'}/><Status title={STATIC_DEMO ? "Synthetic data" : "Analytics"} onClick={readiness.retry} ok={readiness.status === 'ready' ? true : readiness.status === 'error' ? false : null} detail={readiness.status === 'ready' ? (STATIC_DEMO ? 'Local JSON ready' : 'Artifacts ready') : readiness.status === 'error' ? 'Unavailable' : 'Checking'}/><span className="history-pill"><Database size={14}/> {STATIC_DEMO ? 'Browser-based synthetic demo' : PUBLIC_DEMO ? 'Synthetic demonstration' : 'Historical dataset'}</span></div></header><main id="main-content" className="main-content"><Suspense fallback={<Loading label="Opening workspace"/>}><motion.div key={path} initial={{opacity:0,y:8}} animate={{opacity:1,y:0}} transition={{duration:.22}}>{page ?? <div className="not-found"><p className="eyebrow">404 / UNKNOWN ROUTE</p><h1>Workspace not found</h1><Link href="/" className="button primary"><ChevronLeft size={16}/> Return to Command Center</Link></div>}</motion.div></Suspense></main><footer className="footer"><span>SolarGuard AI · Linear regression intelligence</span><span>{STATIC_DEMO ? 'Browser calculations · fictional validation' : PUBLIC_DEMO ? 'Fictional validation, illustrative only' : 'Historical validation, no live telemetry'}</span></footer></div></div>{health.status === 'error' && <div className="global-alert"><ErrorState error={health.error} retry={health.retry}/></div>}</MotionConfig>
}

export default App
