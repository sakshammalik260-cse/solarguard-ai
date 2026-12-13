import { readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, beforeAll, expect, it, vi } from 'vitest'
import { cleanup, render, screen, waitFor } from '@testing-library/react'

vi.stubEnv('VITE_STATIC_DEMO', '1')
vi.stubEnv('VITE_PUBLIC_DEMO', '1')

const { default: App } = await import('../src/App')
const assets = join(process.cwd(), 'public', 'demo-static')
const paths = [
  ['/', 'Solar Intelligence Command Center'],
  ['/plants', 'Plant Explorer'],
  ['/inverters', 'Inverter Explorer'],
  ['/monitoring', 'Performance Monitor'],
  ['/prediction', 'Prediction Lab'],
  ['/simulator', 'What-If Simulator'],
  ['/financial', 'Financial Analytics'],
  ['/mathematics', 'Mathematics Lab'],
  ['/dataset', 'Dataset Explorer'],
] as const

beforeAll(() => {
  vi.stubGlobal('fetch', vi.fn(async (input: string) => {
    const path = String(input)
    if (!path.startsWith('/demo-static/')) throw new Error(`Unexpected live API request: ${path}`)
    return { ok: true, json: async () => JSON.parse(readFileSync(join(assets, path.slice('/demo-static/'.length)), 'utf-8')) }
  }))
})
afterEach(() => { cleanup(); vi.clearAllMocks() })

it.each(paths)('loads %s from synthetic assets without a backend', async (path, title) => {
  window.history.replaceState({}, '', path)
  render(<App />)
  await screen.findByRole('heading', { level: 1, name: title }, { timeout: 10000 })
  await waitFor(() => expect(document.querySelectorAll('.loading')).toHaveLength(0), { timeout: 10000 })
  expect(screen.getByText('PUBLIC DEMO — SYNTHETIC SOLAR DATA')).toBeTruthy()
  expect(screen.getByText(/Browser-local calculations/)).toBeTruthy()
  expect(screen.getByText('Browser demo')).toBeTruthy()
  expect(screen.getByText('Local JSON ready')).toBeTruthy()
  expect(document.querySelectorAll('.error-state')).toHaveLength(0)
  expect(vi.mocked(fetch).mock.calls.every(call => String(call[0]).startsWith('/demo-static/'))).toBe(true)
})
