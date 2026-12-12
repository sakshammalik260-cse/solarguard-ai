import { useEffect, useState } from 'react'

type State<T> = { status: 'loading' } | { status: 'error'; error: Error } | { status: 'ready'; data: T }

export function useResource<T>(key: string, load: (signal: AbortSignal) => Promise<T>): State<T> & { retry: () => void } {
  const [record, setRecord] = useState<{ key: string; value: State<T> }>({ key, value: { status: 'loading' } })
  const [revision, setRevision] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    // Reset to a purposeful loading state when the request identity changes.
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setRecord({ key, value: { status: 'loading' } })
    load(controller.signal).then(data => { if (!controller.signal.aborted) setRecord({ key, value: { status: 'ready', data } }) }).catch((error: unknown) => {
      if (!controller.signal.aborted) setRecord({ key, value: { status: 'error', error: error instanceof Error ? error : new Error('Unknown API error') } })
    })
    return () => controller.abort()
    // Request identity is represented by key; callers pass stable loaders.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, revision])
  return { ...(record.key === key ? record.value : { status: 'loading' as const }), retry: () => setRevision(n => n + 1) }
}
