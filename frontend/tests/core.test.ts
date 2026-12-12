import { afterEach, describe, expect, it, vi } from 'vitest'
import { apiRequest, ApiError, query } from '../src/services/apiClient'
import { apiTime, plantTime, validValidationWindow } from '../src/lib/format'
import { fitOls } from '../src/lib/ols'
import { sameSnapshot } from '../src/components/ui'

afterEach(() => vi.unstubAllGlobals())

describe('API boundary', () => {
  it('serializes filters and sends ordered batch rows to the versioned proxy', async () => {
    const fetcher = vi.fn().mockResolvedValue({ ok: true, json: async () => ({ items: [{ index: 0 }, { index: 1 }] }) })
    vi.stubGlobal('fetch', fetcher)
    const rows = [{ IRRADIATION: 0.2 }, { IRRADIATION: 0.4 }]
    const result = await apiRequest<{ items: { index: number }[] }>(`/predict/batch${query({ plant_id: 4135001, signal: undefined })}`, { method: 'POST', body: { rows } })
    expect(fetcher.mock.calls[0][0]).toBe('/api/v1/predict/batch?plant_id=4135001')
    expect(JSON.parse(fetcher.mock.calls[0][1].body).rows).toEqual(rows)
    expect(result.items.map(item => item.index)).toEqual([0, 1])
  })
  it('normalizes public errors and preserves request ids', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({ ok: false, status: 422, headers: { get: () => 'abc' }, json: async () => ({ error: { code: 'INVALID_WINDOW', message: 'Cross-partition window' }, request_id: 'abc' }) }))
    await expect(apiRequest('/generation/timeseries')).rejects.toMatchObject({ status: 422, code: 'INVALID_WINDOW', requestId: 'abc', message: 'Cross-partition window' })
    expect(new ApiError('x', 503).status).toBe(503)
  })
  it('keeps plant-clock timestamps naive and rejects invalid validation windows', () => {
    expect(plantTime('2020-06-08T13:15:00')).toBe('2020-06-08 13:15')
    expect(apiTime('2020-06-08T13:15')).toBe('2020-06-08T13:15:00')
    expect(validValidationWindow('2020-06-08T00:00', '2020-06-13T00:00')).toBe(true)
    expect(validValidationWindow('2020-06-07T23:45', '2020-06-08T01:00')).toBe(false)
    expect(validValidationWindow('2020-06-12T00:00', '2020-06-11T00:00')).toBe(false)
  })
  it('detects incompatible analytical snapshots', () => {
    const provenance = (snapshot_id: string) => ({ artifact_provenance: { snapshot_id, analysis_partition: 'validation' as const, model_version: '0.3.0', policy_version: '0.4.0', model_training_partition: null } })
    expect(sameSnapshot(provenance('a'), provenance('a'))).toBe(true)
    expect(sameSnapshot(provenance('a'), provenance('b'))).toBe(false)
  })
})

describe('illustrative OLS', () => {
  it('fits slope, intercept, predictions and SSE exactly', () => {
    const fit = fitOls([{ id: 1, x: 0, y: 1 }, { id: 2, x: 1, y: 3 }, { id: 3, x: 2, y: 5 }])
    expect(fit?.slope).toBeCloseTo(2)
    expect(fit?.intercept).toBeCloseTo(1)
    expect(fit?.sse).toBeCloseTo(0)
  })
  it('fits the approved three-point viva example', () => {
    const fit = fitOls([{id:1,x:1,y:2},{id:2,x:2,y:4},{id:3,x:3,y:6}])
    expect(fit?.slope).toBeCloseTo(2)
    expect(fit?.intercept).toBeCloseTo(0)
    expect(fit?.sse).toBeCloseTo(0)
    expect(fit?.residuals.every(value=>Math.abs(value)<1e-10)).toBe(true)
  })
  it('handles insufficient, identical-x and nonfinite points', () => {
    expect(fitOls([{ id: 1, x: 0, y: 1 }])).toBeNull()
    expect(fitOls([{ id: 1, x: 2, y: 1 }, { id: 2, x: 2, y: 5 }])).toBeNull()
    expect(fitOls([{ id: 1, x: 0, y: 1 }, { id: 2, x: NaN, y: 5 }])).toBeNull()
  })
})
