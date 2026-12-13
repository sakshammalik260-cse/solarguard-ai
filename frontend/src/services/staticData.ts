import type { CalibrationExplorer, Dashboard, Dataset, EventList, InverterList, ModelDetail, ModelList, PlantList } from '../types/api'

export type SolarRow = [string, number, string, number, number, number, number]
export type MonitorRow = [string, number, string, number | null, number | null, number | null, number | null, number | null, number | null, number | null, number | null, number | null, boolean, boolean, boolean, boolean, boolean, string, string, string, string | null, string | null, string | null]
export type AvailabilityRow = [string, number, string, boolean, boolean, boolean, string, string | null]
export type LedgerRow = [number, string, string, string, string, number | null, number | null, number | null, boolean]
export interface DemoCatalog {
  dashboard: Dashboard
  plants: PlantList
  inverters: Record<string, InverterList>
  models: ModelList
  model_details: Record<string, ModelDetail>
  dataset: Dataset
  calibration: Record<string, CalibrationExplorer>
}

export const STATIC_DEMO = import.meta.env.VITE_STATIC_DEMO === '1'
const loaded = new Map<string, Promise<unknown>>()

export function loadDemoAsset<T>(name: string): Promise<T> {
  if (!/^[a-z]+\.json$/.test(name)) throw new Error('Invalid static asset name')
  let pending = loaded.get(name)
  if (!pending) {
    pending = fetch(`/demo-static/${name}`).then(async response => {
      if (!response.ok) throw new Error(`Synthetic asset ${name} is unavailable`)
      return response.json() as Promise<unknown>
    }).catch(error => { loaded.delete(name); throw error })
    loaded.set(name, pending)
  }
  return pending as Promise<T>
}

export const demoCatalog = () => loadDemoAsset<DemoCatalog>('catalog.json')
export const demoRows = (partition: 'train' | 'validation') => loadDemoAsset<SolarRow[]>(`${partition}.json`)
export const demoObservations = () => loadDemoAsset<MonitorRow[]>('observations.json')
export const demoAvailability = () => loadDemoAsset<AvailabilityRow[]>('availability.json')
export const demoLedger = () => loadDemoAsset<LedgerRow[]>('ledger.json')
export const demoEvents = () => loadDemoAsset<EventList>('events.json')
