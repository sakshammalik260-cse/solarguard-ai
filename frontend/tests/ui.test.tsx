import { afterEach, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { Link } from '../src/App'
import { FeatureControls, initialFeatures, validFeatures } from '../src/components/models'
import FinancialPage from '../src/pages/Financial'
import { useResource } from '../src/hooks/useResource'
import type { ModelDetail } from '../src/types/api'

afterEach(() => { cleanup(); vi.unstubAllGlobals(); window.history.replaceState({}, '', '/') })

it('navigates with history and supports browser back state', () => {
  vi.spyOn(window, 'scrollTo').mockImplementation(() => {})
  window.history.replaceState({}, '', '/')
  render(<Link href="/plants">Plant Explorer</Link>)
  fireEvent.click(screen.getByText('Plant Explorer'))
  expect(window.location.pathname).toBe('/plants')
})

it('synchronizes slider and numeric feature controls within model support', () => {
  const model = { ordered_features: ['IRRADIATION'], training_feature_ranges: { IRRADIATION: { min: 0, max: 1 } } } as ModelDetail
  const initial = initialFeatures(model)
  expect(initial.IRRADIATION).toBe(0.5)
  const changed = vi.fn()
  render(<FeatureControls model={model} values={initial} onChange={changed}/>)
  fireEvent.change(screen.getByLabelText('IRRADIATION slider'), { target: { value: '0.7' } })
  expect(changed).toHaveBeenCalledWith({ IRRADIATION: 0.7 })
  fireEvent.change(screen.getByLabelText('IRRADIATION numeric input'), { target: { value: '0.8' } })
  expect(changed).toHaveBeenCalledWith({ IRRADIATION: 0.8 })
  expect(validFeatures(model, { IRRADIATION: 1.1 })).toBe(false)
})

it('keeps default financial request native-only and requires explicit assumptions', async () => {
  const response = { window: { start: '2020-06-08T00:00:00', end_exclusive: '2020-06-13T00:00:00' }, plants: [], combined: { status: 'unavailable', estimated_kwh: null, hypothetical_financial_impact: null, currency: null }, artifact_provenance: { snapshot_id: 'test-snapshot', model_version: '0.3.0', policy_version: '0.4.0', analysis_partition: 'validation', model_training_partition: null }, scientific_limitations: [], scenario_assumptions_are_hypothetical: true }
  const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => response })
  vi.stubGlobal('fetch', fetcher)
  render(<FinancialPage/>)
  await screen.findByText('Scenario output')
  expect(JSON.parse(fetcher.mock.calls[0][1].body)).toEqual({})
  expect(screen.getAllByText(/Native only/).length).toBeGreaterThan(0)
  const selectors = screen.getAllByLabelText('Unit interpretation')
  fireEvent.change(selectors[0], { target: { value: 'watt' } })
  await act(async () => { fireEvent.click(screen.getByText('Calculate scenario')) })
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2))
  const explicit = JSON.parse(fetcher.mock.calls[1][1].body)
  expect(explicit.scenarios['4135001'].mode).toBe('watt')
  expect(explicit.scenarios['4136001'].mode).toBe('native')
  fireEvent.change(screen.getByLabelText(/From · plant clock/), { target: { value: '2020-06-09T00:00' } })
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(3))
  expect(JSON.parse(fetcher.mock.calls[2][1].body)).toMatchObject({start:'2020-06-09T00:00:00',end:'2020-06-13T00:00:00'})
})

it('cancels an in-flight financial scenario when assumptions change', async () => {
  const response = { window: { start: '2020-06-08T00:00:00', end_exclusive: '2020-06-13T00:00:00' }, plants: [], combined: { status: 'unavailable', estimated_kwh: null, hypothetical_financial_impact: null, currency: null }, artifact_provenance: { snapshot_id: 'test-snapshot', model_version: '0.3.0', policy_version: '0.4.0', analysis_partition: 'validation', model_training_partition: null } }
  const fetcher = vi.fn().mockResolvedValueOnce({ ok: true, json: async () => response }).mockImplementationOnce(() => new Promise(() => {}))
  vi.stubGlobal('fetch', fetcher)
  render(<FinancialPage/>)
  await screen.findByText('Scenario output')
  fireEvent.click(screen.getByText('Calculate scenario'))
  await waitFor(() => expect(fetcher).toHaveBeenCalledTimes(2))
  const signal = fetcher.mock.calls[1][1].signal as AbortSignal
  fireEvent.change(screen.getAllByLabelText('Unit interpretation')[0], { target: { value: 'watt' } })
  expect(signal.aborted).toBe(true)
  expect(screen.getByText('Calculate scenario').hasAttribute('disabled')).toBe(false)
})

it('prevents an old response from replacing the latest filter', async () => {
  let resolveOld!: (value: string) => void
  const old = new Promise<string>(resolve => { resolveOld = resolve })
  const { result, rerender } = renderHook(({ key }: { key: string }) => useResource(key, () => key === 'old' ? old : Promise.resolve('new')), { initialProps: { key: 'old' } })
  rerender({ key: 'new' })
  await waitFor(() => expect(result.current).toMatchObject({ status: 'ready', data: 'new' }))
  await act(async () => resolveOld('old'))
  expect(result.current).toMatchObject({ status: 'ready', data: 'new' })
})
