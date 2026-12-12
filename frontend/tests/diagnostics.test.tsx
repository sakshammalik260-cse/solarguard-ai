import { afterEach, expect, it, vi } from 'vitest'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { ComparisonPanel, RegressionEvidence, ResidualExplorer } from '../src/components/diagnostics'

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const provenance = { snapshot_id:'fixture', model_version:'0.3.0', policy_version:'0.4.0', analysis_partition:'validation', model_training_partition:null }

it('shows matched power coverage and lets users hide a series', async () => {
  const response = { items:[{timestamp:'2020-06-08T08:00:00',actual_power:10,observed_prediction:11,reference_prediction:12,contributing_observations:1,possible_observations:2}],eligible_observations:1,possible_observations:2,population_rule:'Matched rows only',artifact_provenance:provenance }
  const fetcher = vi.fn().mockResolvedValue({ok:true,json:async()=>response})
  vi.stubGlobal('fetch',fetcher)
  render(<ComparisonPanel plant={4135001} expected={{artifact_provenance:provenance}}/>)
  await screen.findByText(/1 matched of 2 expected/)
  expect(fetcher.mock.calls[0][0]).toContain('/monitoring/timeseries?plant_id=4135001')
  fireEvent.click(screen.getByLabelText('Operational reference'))
  expect((screen.getByLabelText('Operational reference') as HTMLInputElement).checked).toBe(false)
})

it('replaces a reference residual request when the type changes', async () => {
  const fetcher = vi.fn().mockResolvedValue({ok:true,json:async()=>({items:[],artifact_provenance:provenance})})
  vi.stubGlobal('fetch',fetcher)
  render(<ResidualExplorer plant={4135001}/>)
  await waitFor(()=>expect(fetcher).toHaveBeenCalledTimes(1))
  fireEvent.change(screen.getByLabelText('Residual source'),{target:{value:'observed'}})
  await waitFor(()=>expect(fetcher.mock.calls[1][0]).toContain('residual_type=observed'))
})

it('labels measured, raw fitted and applied regression values separately', async () => {
  const response = {
    items:[{timestamp:'2020-06-08T08:00:00',inverter_id:'A',irradiation:0.1,actual_power:0,raw_prediction:-2,applied_prediction:0}],
    sample_count:1,eligible_population_size:5,sampling_method:'Evenly spaced',eligibility_rule:'Supported rows',artifact_provenance:provenance,
  }
  vi.stubGlobal('fetch',vi.fn().mockResolvedValue({ok:true,json:async()=>response}))
  render(<RegressionEvidence modelId="M1_plant_1_slr_observed" plant={4135001}/>)
  expect(await screen.findByText(/orange line is the raw fitted regression/i)).toBeTruthy()
  expect(screen.getByText(/applied predictions clip raw values at zero/i)).toBeTruthy()
  cleanup()
  render(<RegressionEvidence modelId="M2_plant_1_mlr_observed" plant={4135001}/>)
  expect(await screen.findByText(/measured versus applied predicted output/i)).toBeTruthy()
})
