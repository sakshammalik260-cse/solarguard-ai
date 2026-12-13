export const PUBLIC_DEMO = import.meta.env.VITE_PUBLIC_DEMO === '1'
export const VALIDATION_START = '2020-06-08T00:00:00'
export const VALIDATION_END = '2020-06-13T00:00:00'
export const PLANTS = [4135001, 4136001] as const
export const number = (value: number | null | undefined, digits = 0) => value == null || !Number.isFinite(value) ? 'Unavailable' : new Intl.NumberFormat('en-US', { maximumFractionDigits: digits }).format(value)
export const percent = (value: number | null | undefined) => value == null ? 'Unavailable' : `${number(value, 1)}%`
export const plantLabel = (id: number) => PUBLIC_DEMO
  ? id === 4135001 ? 'Aster (fictional)' : id === 4136001 ? 'Boreal (fictional)' : `Demo plant ${id}`
  : id === 4135001 ? 'Plant 1' : id === 4136001 ? 'Plant 2' : `Plant ${id}`
export const modelLabel = (id: string) => PUBLIC_DEMO ? `DEMO ${id.replace(/^DEMO_/, '').split('_')[0]}` : id.split('_')[0]
export const plantTime = (value: string) => value.replace('T', ' ').slice(0, 16)
export const inputTime = (value: string) => value.slice(0, 16)
export const apiTime = (value: string) => value.length === 16 ? `${value}:00` : value
export function validValidationWindow(start: string, end: string): boolean {
  const a = apiTime(start), b = apiTime(end)
  return a >= VALIDATION_START && b <= VALIDATION_END && a < b && (Date.parse(`${b}Z`) - Date.parse(`${a}Z`)) <= 7 * 86400000
}
