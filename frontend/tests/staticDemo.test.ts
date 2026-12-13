import { beforeAll, describe, expect, it, vi } from 'vitest'
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { staticRequest, StaticDemoError } from '../src/services/staticApi'

const assets = join(process.cwd(), 'public', 'demo-static')
const references = JSON.parse(readFileSync(join(process.cwd(), 'tests', 'fixtures', 'staticReference.json'), 'utf-8')) as { path: string; body?: object; response: unknown }[]

function expectEquivalent(actual: unknown, expected: unknown, location = 'response'): void {
  if (typeof expected === 'number') {
    expect(typeof actual, location).toBe('number')
    expect(Math.abs((actual as number) - expected), location).toBeLessThanOrEqual(1e-8 * Math.max(1, Math.abs(expected)))
  } else if (Array.isArray(expected)) {
    expect(Array.isArray(actual), location).toBe(true)
    expect((actual as unknown[]).length, location).toBe(expected.length)
    expected.forEach((item, index) => expectEquivalent((actual as unknown[])[index], item, `${location}[${index}]`))
  } else if (expected !== null && typeof expected === 'object') {
    expect(actual !== null && typeof actual === 'object', location).toBe(true)
    expect(Object.keys(actual as object).sort(), location).toEqual(Object.keys(expected).sort())
    Object.entries(expected).forEach(([key, value]) => expectEquivalent((actual as Record<string, unknown>)[key], value, `${location}.${key}`))
  } else expect(actual, location).toEqual(expected)
}
const GET = [
  '/health', '/readiness', '/dashboard/overview', '/plants', '/plants/4135001',
  '/plants/4135001/inverters', '/models', '/models/DEMO_M1_plant_1_slr_observed',
  '/generation/timeseries?plant_id=4135001', '/monitoring/summary', '/monitoring/events',
  '/monitoring/availability', '/analytics/energy', '/dataset/summary',
  '/monitoring/observations', '/monitoring/timeseries?plant_id=4135001',
  '/models/DEMO_M1_plant_1_slr_observed/observations',
  '/monitoring/residuals?plant_id=4135001', '/monitoring/calibration',
  '/monitoring/availability-grid',
]
const POST: [string, object][] = [
  ['/predict', { plant_id: 4135001, features: { IRRADIATION: 0.5 } }],
  ['/predict/batch', { plant_id: 4135001, rows: [{ IRRADIATION: 0.5 }] }],
  ['/analytics/financial', {}],
  ['/simulator', { plant_id: 4135001, baseline: { IRRADIATION: 0.4 }, modified: { IRRADIATION: 0.5 } }],
]

beforeAll(() => {
  vi.stubGlobal('fetch', vi.fn(async (input: string) => {
    const name = String(input).replace('/demo-static/', '')
    return { ok: true, json: async () => JSON.parse(readFileSync(join(assets, name), 'utf-8')) }
  }))
})

describe('static synthetic API', () => {
  it('matches 24 synthetic Python API reference calculations and projections', async () => {
    expect(references).toHaveLength(24)
    for (const item of references) {
      const result = await staticRequest(item.path, item.body === undefined ? {} : { method: 'POST', body: item.body })
      expectEquivalent(result, item.response, item.path)
    }
  })

  it('serves every existing operation without a Python API', async () => {
    for (const path of GET) {
      const result = await staticRequest<Record<string, unknown>>(path)
      expect(result).toBeTruthy()
      if (!['/health', '/readiness'].includes(path)) expect((result.artifact_provenance as Record<string, unknown>).edition).toBe('synthetic_demo')
    }
    for (const [path, body] of POST) {
      const result = await staticRequest<Record<string, unknown>>(path, { method: 'POST', body })
      expect((result.artifact_provenance as Record<string, unknown>).edition).toBe('synthetic_demo')
    }
    expect(GET.length + POST.length).toBe(24)
  })

  it('keeps physical and monetary estimates behind explicit compatible assumptions', async () => {
    const native = await staticRequest<{ plants: { estimated_kwh: number | null; hypothetical_financial_impact: number | null }[]; combined: { estimated_kwh: number | null } }>('/analytics/financial', { body: {} })
    expect(native.plants.every(item => item.estimated_kwh === null && item.hypothetical_financial_impact === null)).toBe(true)
    expect(native.combined.estimated_kwh).toBeNull()
    const one = await staticRequest<{ combined: { estimated_kwh: number | null } }>('/analytics/financial', { body: { scenarios: { 4135001: { mode: 'watt', tariff_per_kwh: 8 } } } })
    expect(one.combined.estimated_kwh).toBeNull()
    const compatible = await staticRequest<{ plants: { estimated_kwh: number }[]; combined: { estimated_kwh: number } }>('/analytics/financial', { body: { scenarios: { 4135001: { mode: 'watt', tariff_per_kwh: 8 }, 4136001: { mode: 'watt', tariff_per_kwh: 8 } } } })
    expect(compatible.combined.estimated_kwh).toBeCloseTo(compatible.plants.reduce((sum, item) => sum + item.estimated_kwh, 0), 10)
    const mismatch = await staticRequest<{ combined: { estimated_kwh: number | null } }>('/analytics/financial', { body: { scenarios: { 4135001: { mode: 'watt', tariff_per_kwh: 8, currency: 'INR' }, 4136001: { mode: 'watt', tariff_per_kwh: 8, currency: 'USD' } } } })
    expect(mismatch.combined.estimated_kwh).toBeNull()
  })

  it('retains matched comparison populations and reserved-window rejection', async () => {
    const series = await staticRequest<{ items: { contributing_observations: number; actual_power: number | null; observed_prediction: number | null; reference_prediction: number | null }[] }>('/monitoring/timeseries?plant_id=4135001&resolution=15min')
    for (const point of series.items) expect([point.actual_power, point.observed_prediction, point.reference_prediction].every(value => value === null)).toBe(point.contributing_observations === 0)
    await expect(staticRequest('/generation/timeseries?plant_id=4135001&start=2020-06-13T00:00:00&end=2020-06-13T01:00:00')).rejects.toMatchObject({ status: 403, code: 'RESERVED_PARTITION' } satisfies Partial<StaticDemoError>)
    await expect(staticRequest('/models/DEMO_M1_plant_1_slr_observed/observations?partition=test')).rejects.toMatchObject({ status: 422, code: 'INVALID_PARTITION' } satisfies Partial<StaticDemoError>)
  })

  it('verifies static asset SHA-256 integrity and absence of reserved test dates', () => {
    const manifest = JSON.parse(readFileSync(join(assets, 'manifest.json'), 'utf-8')) as {
      edition: string
      generator_seed: number
      reserved_partition_excluded: boolean
      source_partitions: string[]
      asset_sha256: Record<string, string>
    }
    expect(manifest.edition).toBe('synthetic_demo')
    expect(manifest.generator_seed).toBe(26013)
    expect(manifest.reserved_partition_excluded).toBe(true)
    expect(manifest.source_partitions).toEqual(['train', 'validation'])
    for (const [name, expectedHash] of Object.entries(manifest.asset_sha256)) {
      const content = readFileSync(join(assets, name))
      const actualHash = createHash('sha256').update(content).digest('hex').toUpperCase()
      expect(actualHash, name).toBe(expectedHash)
      const text = content.toString('utf-8')
      for (const day of ['2020-06-14', '2020-06-15', '2020-06-16', '2020-06-17']) expect(text, `${name}:${day}`).not.toContain(day)
    }
  })
})
