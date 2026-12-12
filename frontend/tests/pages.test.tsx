import { afterEach, beforeEach, expect, it, vi } from 'vitest'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { Mock } from 'vitest'

vi.mock('../src/services/apiClient', () => ({ get: vi.fn(), post: vi.fn(), query: (input: Record<string, string | number | undefined>) => { const s = new URLSearchParams(); Object.entries(input).forEach(([k,v]) => { if(v!==undefined&&v!=='')s.set(k,String(v)) }); return `?${s}` } }))
vi.mock('../src/components/charts', () => ({ HistoryChart: () => <div>Historical chart</div>, SignalChart: () => <div>Signal chart</div>, CurveChart: () => <div>Regression curve</div>, EventTimeline: () => <div>Event timeline</div> }))
vi.mock('../src/components/diagnostics', () => ({ ComparisonPanel: () => <div>Comparison chart</div>, AvailabilityPanel: () => <div>Availability grid</div>, ResidualExplorer: () => <div>Residual chart</div>, CalibrationPanel: () => <div>Calibration explorer</div>, RegressionEvidence: () => <div>Measured regression evidence</div> }))

import { get, post } from '../src/services/apiClient'
import Prediction from '../src/pages/Prediction'
import Simulator from '../src/pages/Simulator'
import Monitoring from '../src/pages/Monitoring'
import Inverters from '../src/pages/Inverters'
import Mathematics from '../src/pages/Mathematics'

const provenance = { snapshot_id:'fixture', model_version:'0.3.0', policy_version:'0.4.0-provisional', analysis_partition:'validation', model_training_partition:null }
const summary = { model_id:'M1_plant_1_slr_observed', plant_id:4135001, model_type:'simple_linear_regression', training_objective:'observed_generation', selected:true, training_partition:'train', validation_metrics_partition:'validation' }
const detail = { ...summary, ordered_features:['IRRADIATION'], intercept:7, coefficients:{IRRADIATION:100}, equation:'AC_POWER = 7 + 100 * IRRADIATION', train_row_count:100, train_date_range:{start:'2020-05-15',end:'2020-06-07'}, training_feature_ranges:{IRRADIATION:{min:0,max:1}}, prediction_policy:'clip_zero', selection_rationale:'Fixture selection', validation_overall:{mae:1,mse:2,rmse:1.4,r2:0.8,mean_signed_residual:0}, validation_daytime:{mae:2,mse:3,rmse:1.7,r2:0.7,mean_signed_residual:0}, artifact_provenance:provenance }

beforeEach(() => {
  (get as Mock).mockImplementation((path: string) => {
    if(path==='/models') return Promise.resolve({items:[summary],artifact_provenance:provenance})
    if(path.startsWith('/models/')) return Promise.resolve(detail)
    throw new Error(`Unexpected fixture GET: ${path}`)
  });
  (post as Mock).mockImplementation((path: string, body: { rows?: Record<string,number>[] }) => {
    if(path==='/predict') return Promise.resolve({raw_prediction:57,applied_prediction:57,prediction_policy:'clip_zero',applicability:'supported',warnings:[],artifact_provenance:provenance})
    if(path==='/predict/batch') return Promise.resolve({items:body.rows?.map((row,index)=>({index,raw_prediction:7+100*row.IRRADIATION,applied_prediction:7+100*row.IRRADIATION,applicability:'supported',warnings:[]})),artifact_provenance:provenance})
    if(path==='/simulator') return Promise.resolve({baseline_prediction:0,modified_prediction:50,absolute_change:50,percentage_change:null,equation:detail.equation,artifact_provenance:provenance})
    throw new Error(`Unexpected fixture POST: ${path}`)
  })
})
afterEach(() => { cleanup(); vi.clearAllMocks() })

it('renders real metadata-driven prediction controls and an ordered batch sweep', async () => {
  render(<Prediction/>)
  expect(screen.getByText(/Opening|Loading analytical data/)).toBeTruthy()
  await screen.findByText('Predicted inverter AC power')
  await waitFor(() => expect(screen.getByText('Regression curve', {selector:'div'})).toBeTruthy())
  expect(screen.getByLabelText('IRRADIATION slider')).toBeTruthy()
  await waitFor(() => expect((post as Mock).mock.calls.some(call => call[0]==='/predict/batch')).toBe(true))
  const batch = (post as Mock).mock.calls.find(call => call[0]==='/predict/batch')!
  expect(batch[1].rows).toHaveLength(41)
  expect(batch[1].rows[0].IRRADIATION).toBe(0)
  expect(batch[1].rows[40].IRRADIATION).toBe(1)
  expect(screen.getByText(detail.equation)).toBeTruthy()
})

it('handles simulator percentage null without inventing a ratio', async () => {
  render(<Simulator/>)
  await screen.findByText('Run model comparison')
  await waitFor(() => expect(screen.getAllByLabelText('IRRADIATION slider')).toHaveLength(2))
  await act(async () => fireEvent.click(screen.getByText('Run model comparison')))
  expect(screen.getByText(/Unavailable · baseline near zero/)).toBeTruthy()
})

it('paginates monitoring events without replacing original event timestamps', async () => {
  const event = { event_id:'event-1', plant_id:4135001, inverter_id:'A', signal_type:'reference_gap', confirmation_timestamp:'2020-06-09T10:30:00', start_timestamp:'2020-06-09T10:00:00', last_observed_timestamp:'2020-06-09T11:00:00', original_elapsed_duration_minutes:60, overlap_duration_minutes:30, observation_count:5, termination_reason:'unflagged', inspection_recommendations:[] }
  ;(get as Mock).mockImplementation((path: string) => {
    if(path.startsWith('/monitoring/summary')) return Promise.resolve({observation_count:20,monitoring_eligible_count:10,statistical_threshold_eligible_count:10,energy_eligible_endpoint_count:10,unique_affected_observations:3,multiple_signal_observations:1,signals:{statistical_deviation:1,reference_gap:3,zero_output:0},artifact_provenance:provenance})
    if(path.startsWith('/monitoring/availability')) return Promise.resolve({expected_observations:20,generation_present:20,missing_inverter_observation:0,recorded_zero_generation:0,artifact_provenance:provenance})
    if(path.startsWith('/monitoring/events')) return Promise.resolve({items:[event],total:21,artifact_provenance:provenance})
    throw new Error(path)
  })
  render(<Monitoring/>)
  await screen.findByText('event-1')
  fireEvent.click(screen.getByText('Inspect'))
  expect(screen.getByText('2020-06-09 10:00')).toBeTruthy()
  fireEvent.click(screen.getByText('Next'))
  await waitFor(() => expect((get as Mock).mock.calls.some(call => call[0].includes('offset=20'))).toBe(true))
})

it('selects a known inverter and requests its own history', async () => {
  ;(get as Mock).mockImplementation((path: string) => {
    if(path.includes('/inverters?')) return Promise.resolve({items:[{inverter_id:'A',modeling_observations:10,expected_observations:10,eligible_observations:5,persistent_events:1,native_power_unit_hours:2,recommendations:[{action:'Inspect logs',evidence:'1 persistent event'}]},{inverter_id:'B',modeling_observations:10,expected_observations:10,eligible_observations:4,persistent_events:0,native_power_unit_hours:null,recommendations:[]}],artifact_provenance:provenance})
    if(path.startsWith('/generation/timeseries')) return Promise.resolve({items:[],artifact_provenance:provenance})
    if(path.startsWith('/monitoring/summary')) return Promise.resolve({unique_affected_observations:1,signals:{statistical_deviation:0,reference_gap:1,zero_output:0},multiple_signal_observations:0,artifact_provenance:provenance})
    if(path.startsWith('/monitoring/events')) return Promise.resolve({items:[],artifact_provenance:provenance})
    throw new Error(path)
  })
  render(<Inverters/>)
  await waitFor(() => expect(screen.getByText('A · generation history')).toBeTruthy())
  fireEvent.change(screen.getByLabelText('Inverter', {exact:true}), {target:{value:'B'}})
  await waitFor(() => expect((get as Mock).mock.calls.some(call => call[0].includes('inverter_id=B'))).toBe(true))
})

it('loads the actual model sweep after metadata becomes ready', async () => {
  render(<Mathematics/>)
  await waitFor(() => expect((post as Mock).mock.calls.some(call=>call[0]==='/predict/batch')).toBe(true))
  await screen.findByText('Regression curve')
  expect(screen.queryByText('Baseline predictors do not support inference')).toBeNull()
  expect(screen.getByText('88.75 native unit-hours')).toBeTruthy()
})
