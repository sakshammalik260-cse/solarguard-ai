/** Browser-side implementation of the existing API over synthetic-only assets. */

import type { Availability, AvailabilityGrid, BatchPrediction, CalibrationExplorer, ComparisonSeries, Dashboard, Dataset, Energy, EventList, Financial, InverterList, ModelDetail, ModelList, ModelObservationSample, MonitoringSummary, ObservationList, PlantEnergy, PlantList, Prediction, Provenance, ResidualSample, Simulation, TimeSeries } from '../types/api'
import { ApiError } from './errors'
import { demoAvailability, demoCatalog, demoEvents, demoLedger, demoObservations, demoRows } from './staticData'
import type { AvailabilityRow, DemoCatalog, MonitorRow } from './staticData'

const TRAIN_START = '2020-05-15T00:00:00'
const VALIDATION_START = '2020-06-08T00:00:00'
const VALIDATION_END = '2020-06-13T00:00:00'
const SIGNALS = ['statistical_deviation', 'reference_gap', 'zero_output'] as const
const IDS = [4135001, 4136001]

export class StaticDemoError extends ApiError {
  constructor(status: number, code: string, message: string) {
    super(message, status, code)
    this.name = 'StaticDemoError'
  }
}
const fail = (status: number, code: string, message: string): never => { throw new StaticDemoError(status, code, message) }
const iso = (value: string) => value.replace(' ', 'T').slice(0, 19)
const stamp = (value: number) => new Date(value).toISOString().slice(0, 19)
const millis = (value: string) => Date.parse(`${iso(value)}Z`)
const finite = (value: unknown): value is number => typeof value === 'number' && Number.isFinite(value)
const integer = (value: string | null, fallback: number) => value === null ? fallback : Number(value)
const param = (params: URLSearchParams, key: string) => params.get(key) || null
const plant = (catalog: DemoCatalog, value: number) => {
  if (!catalog.plants.items.some(item => item.plant_id === value)) fail(404, 'UNKNOWN_PLANT', 'Unknown fictional plant')
  return value
}
const inverter = (catalog: DemoCatalog, pid: number | null, value: string | null) => {
  if (value && pid === null) fail(422, 'PLANT_REQUIRED', 'Plant is required with inverter')
  if (value && !catalog.inverters[String(pid)]?.items.some(item => item.inverter_id === value)) fail(404, 'UNKNOWN_INVERTER', 'Unknown fictional inverter')
}
const pagination = (params: URLSearchParams, defaultLimit: number) => {
  const limit = integer(param(params, 'limit'), defaultLimit), offset = integer(param(params, 'offset'), 0)
  if (!Number.isInteger(limit) || limit < 1 || limit > 500 || !Number.isInteger(offset) || offset < 0) fail(422, 'INVALID_PAGE', 'Limit must be 1–500 and offset nonnegative')
  return { limit, offset }
}
const windowFor = (params: URLSearchParams, validationOnly = true, aligned = false) => {
  const start = iso(param(params, 'start') || VALIDATION_START)
  const end = iso(param(params, 'end') || VALIDATION_END)
  const left = millis(start), right = millis(end)
  if (!Number.isFinite(left) || !Number.isFinite(right)) fail(422, 'INVALID_WINDOW', 'Use ISO plant-clock timestamps')
  if (end > VALIDATION_END || start >= VALIDATION_END) fail(403, 'RESERVED_PARTITION', 'The requested partition is reserved')
  if (start < (validationOnly ? VALIDATION_START : TRAIN_START) || right <= left || right - left > 7 * 86400000) fail(422, 'INVALID_WINDOW', 'Window is outside the authorized range')
  if (aligned && (left % 900000 !== 0 || right % 900000 !== 0)) fail(422, 'INVALID_WINDOW', 'Window boundaries must align to 15 minutes')
  if (!validationOnly && start < VALIDATION_START && end > VALIDATION_START) fail(422, 'INVALID_WINDOW', 'Query one partition at a time')
  return { start, end_exclusive: end }
}
const provenance = (catalog: DemoCatalog, partition: Provenance['analysis_partition'] = 'validation', model = false): Provenance => ({
  ...catalog.dashboard.artifact_provenance,
  analysis_partition: partition,
  model_training_partition: model ? 'train' : null,
})
const slots = (start: string, end: string, step = 900000) => {
  const result: string[] = []
  for (let t = millis(start); t < millis(end); t += step) result.push(stamp(t))
  return result
}
const bucket = (value: string, resolution: string) => resolution === 'day' ? `${value.slice(0, 10)}T00:00:00` : resolution === 'hour' ? `${value.slice(0, 13)}:00:00` : value
const sum = (values: number[]) => values.reduce((a, b) => a + b, 0)
const mean = (values: number[]) => sum(values) / values.length
const signals = (rows: MonitorRow[]) => ({ statistical_deviation: rows.filter(r => r[14]).length, reference_gap: rows.filter(r => r[15]).length, zero_output: rows.filter(r => r[16]).length })
const match = (row: { 0: string; 1: number; 2: string }, start: string, end: string, pid: number | null, inv: string | null) => row[0] >= start && row[0] < end && (pid === null || row[1] === pid) && (inv === null || row[2] === inv)
const rowOrder = (a: { 0: string; 1: number; 2: string }, b: { 0: string; 1: number; 2: string }) => a[0].localeCompare(b[0]) || a[1] - b[1] || a[2].localeCompare(b[2])
const optionalPlant = (catalog: DemoCatalog, params: URLSearchParams) => {
  const raw = param(params, 'plant_id')
  return raw === null ? null : plant(catalog, Number(raw))
}
const filtered = <T extends MonitorRow | AvailabilityRow>(rows: T[], catalog: DemoCatalog, params: URLSearchParams, start: string, end: string) => {
  const pid = optionalPlant(catalog, params), inv = param(params, 'inverter_id')
  inverter(catalog, pid, inv)
  return rows.filter(row => match(row, start, end, pid, inv))
}
const sample = <T,>(rows: T[], limit: number): T[] => rows.length <= limit ? rows : limit === 1 ? [rows[0]] : Array.from({ length: limit }, (_, i) => rows[Math.floor(i * (rows.length - 1) / (limit - 1))])

function detail(catalog: DemoCatalog, modelId: string | null, pid?: number): ModelDetail {
  const chosen = modelId || catalog.plants.items.find(item => item.plant_id === pid)?.selected_observed_model_id
  const model = chosen && catalog.model_details[chosen]
  if (!model) return fail(404, 'UNKNOWN_MODEL', 'Unknown synthetic model')
  if (pid !== undefined && model.plant_id !== pid) fail(422, 'MODEL_PLANT_MISMATCH', 'Model belongs to another plant')
  return model
}

export function computePrediction(model: ModelDetail, values: Record<string, number>) {
  if (!['simple_linear_regression', 'multiple_linear_regression'].includes(model.model_type)) fail(422, 'UNSUPPORTED_MODEL', 'Prediction requires a regression model')
  if (!values || typeof values !== 'object' || Array.isArray(values)) fail(422, 'UNSUPPORTED_INPUT_DOMAIN', 'Feature mapping is required')
  const features = model.ordered_features
  if (Object.keys(values).length !== features.length || features.some(f => !Object.hasOwn(values, f))) fail(422, 'UNSUPPORTED_INPUT_DOMAIN', 'Feature set differs from the model contract')
  for (const feature of features) {
    const value = values[feature], bounds = model.training_feature_ranges[feature]
    if (!finite(value) || value < bounds.min || value > bounds.max) fail(422, 'UNSUPPORTED_INPUT_DOMAIN', 'Input is outside the model training range')
  }
  if (model.training_objective === 'operational_reference' && values.IRRADIATION < 0.01) fail(422, 'UNSUPPORTED_INPUT_DOMAIN', 'Outside the operational-reference domain')
  const raw = model.intercept + sum(features.map(feature => model.coefficients[feature] * values[feature]))
  if (!Number.isFinite(raw)) fail(422, 'NUMERIC_RESULT_NOT_FINITE', 'Prediction arithmetic is non-finite')
  return { raw_prediction: raw, applied_prediction: Math.max(0, raw), applicability: 'supported', warnings: [] as string[] }
}

function prediction(catalog: DemoCatalog, body: Record<string, unknown>, batch: boolean) {
  const pid = plant(catalog, Number(body.plant_id))
  const model = detail(catalog, typeof body.model_id === 'string' ? body.model_id : null, pid)
  const rows = batch ? body.rows : [body.features]
  if (!Array.isArray(rows) || rows.length < 1 || rows.length > 500) fail(422, 'INVALID_BATCH_SIZE', 'Batch must contain 1–500 rows')
  const results = (rows as Record<string, number>[]).map(row => computePrediction(model, row))
  const shared = { model_id: model.model_id, model_version: model.model_version, plant_id: pid, training_objective: model.training_objective, prediction_policy: model.prediction_policy, unit: 'dataset_native_AC_POWER_per_reporting_inverter', artifact_provenance: provenance(catalog, 'interactive_input', true) }
  return batch ? { ...shared, items: results.map((result, index) => ({ index, ...result })), count: results.length } as BatchPrediction : { ...shared, ...results[0] } as Prediction
}

function simulator(catalog: DemoCatalog, body: Record<string, unknown>): Simulation {
  const pid = plant(catalog, Number(body.plant_id))
  const model = detail(catalog, typeof body.model_id === 'string' ? body.model_id : null, pid)
  const baseline = computePrediction(model, body.baseline as Record<string, number>).applied_prediction
  const modified = computePrediction(model, body.modified as Record<string, number>).applied_prediction
  const change = modified - baseline
  return { model_id: model.model_id, model_version: model.model_version, baseline_prediction: baseline, modified_prediction: modified, absolute_change: change, percentage_change: Math.abs(baseline) > 1e-9 ? 100 * change / baseline : null, equation: model.equation, prediction_policy: model.prediction_policy, applicability: 'supported', warnings: [], scientific_limitations: ['Fitted responses are not causal effects or guaranteed future generation.'], artifact_provenance: provenance(catalog, 'interactive_input', true) }
}

async function timeseries(catalog: DemoCatalog, params: URLSearchParams): Promise<TimeSeries> {
  const pid = plant(catalog, Number(param(params, 'plant_id'))), inv = param(params, 'inverter_id')
  inverter(catalog, pid, inv)
  const resolution = param(params, 'resolution') || 'hour'
  const aggregation = param(params, 'aggregation') || 'sum_reporting_inverters'
  if (!['15min', 'hour', 'day'].includes(resolution) || !['sum_reporting_inverters', 'mean_inverter'].includes(aggregation)) fail(422, 'INVALID_AGGREGATION', 'Unsupported resolution or aggregation')
  const window = windowFor(params, false, true), { limit, offset } = pagination(params, 500)
  const partition = window.start < VALIDATION_START ? 'train' : 'validation'
  const source = await demoRows(partition)
  const byTime = new Map<string, number[]>()
  for (const row of source) if (match(row, window.start, window.end_exclusive, pid, inv)) {
    const values = byTime.get(row[0]) || []
    values.push(row[3])
    byTime.set(row[0], values)
  }
  const groups = new Map<string, { value: number | null; count: number }[]>()
  for (const time of slots(window.start, window.end_exclusive)) {
    const values = byTime.get(time) || []
    const key = bucket(time, resolution), group = groups.get(key) || []
    group.push({ value: values.length ? aggregation === 'sum_reporting_inverters' ? sum(values) : mean(values) : null, count: values.length })
    groups.set(key, group)
  }
  const items = [...groups].map(([timestamp, group]) => {
    const observed = group.flatMap(item => item.value === null ? [] : [item.value])
    return { timestamp, power_native: observed.length ? mean(observed) : null, observed_inverter_count: sum(group.map(item => item.count)) / group.length, expected_inverter_count: inv ? 1 : catalog.inverters[String(pid)].total, observed_timestamp_count: observed.length, expected_timestamp_count: group.length, aggregation: resolution === '15min' ? 'instantaneous_power' : 'temporal_mean_of_timestamp_power' }
  })
  return { window, plant_id: pid, inverter_id: inv, resolution, aggregation, items: items.slice(offset, offset + limit), total: items.length, limit, offset, artifact_provenance: provenance(catalog, partition) } as TimeSeries
}

async function monitoring(catalog: DemoCatalog, params: URLSearchParams): Promise<MonitoringSummary> {
  const window = windowFor(params, true, true)
  const [all, eventList] = await Promise.all([demoObservations(), demoEvents()])
  const rows = filtered(all, catalog, params, window.start, window.end_exclusive)
  const pid = optionalPlant(catalog, params), inv = param(params, 'inverter_id')
  const events = eventList.items.filter(event => event.confirmation_timestamp >= window.start && event.confirmation_timestamp < window.end_exclusive && (pid === null || event.plant_id === pid) && (inv === null || event.inverter_id === inv))
  const count = (signal: typeof SIGNALS[number]) => events.filter(event => event.signal_type === signal).length
  return { window, observation_count: rows.length, monitoring_eligible_count: rows.filter(row => row[12]).length, statistical_threshold_eligible_count: rows.filter(row => row[11] !== null).length, energy_eligible_endpoint_count: rows.filter(row => row[13]).length, unique_affected_observations: rows.filter(row => row[14] || row[15] || row[16]).length, multiple_signal_observations: rows.filter(row => Number(row[14]) + Number(row[15]) + Number(row[16]) > 1).length, signals: signals(rows), persistent_events_by_signal: { statistical_deviation: count('statistical_deviation'), reference_gap: count('reference_gap'), zero_output: count('zero_output') }, policy: catalog.dashboard.policy, scientific_limitations: catalog.dashboard.scientific_limitations, artifact_provenance: provenance(catalog) }
}

async function events(catalog: DemoCatalog, params: URLSearchParams): Promise<EventList> {
  const window = windowFor(params), { limit, offset } = pagination(params, 50)
  const pid = optionalPlant(catalog, params), inv = param(params, 'inverter_id')
  inverter(catalog, pid, inv)
  const signal = param(params, 'signal'), semantics = param(params, 'semantics') || 'confirmed_within'
  if (signal && !SIGNALS.includes(signal as typeof SIGNALS[number])) fail(422, 'UNKNOWN_SIGNAL', 'Unknown monitoring signal')
  if (!['confirmed_within', 'overlaps'].includes(semantics)) fail(422, 'INVALID_EVENT_SEMANTICS', 'Unknown event-window semantics')
  const source = await demoEvents()
  const matching = source.items.filter(event => (pid === null || event.plant_id === pid) && (inv === null || event.inverter_id === inv) && (!signal || event.signal_type === signal) && (semantics === 'confirmed_within' ? event.confirmation_timestamp >= window.start && event.confirmation_timestamp < window.end_exclusive : event.start_timestamp < window.end_exclusive && event.last_observed_timestamp >= window.start))
  const items = matching.slice(offset, offset + limit).map(event => ({ ...event, overlap_duration_minutes: Math.max(0, (Math.min(millis(event.last_observed_timestamp), millis(window.end_exclusive)) - Math.max(millis(event.start_timestamp), millis(window.start))) / 60000), began_before_window: event.start_timestamp < window.start }))
  return { window, semantics, items, total: matching.length, limit, offset, artifact_provenance: provenance(catalog) }
}

async function availability(catalog: DemoCatalog, params: URLSearchParams): Promise<Availability> {
  const window = windowFor(params, true, true)
  const rows = filtered(await demoAvailability(), catalog, params, window.start, window.end_exclusive).sort(rowOrder)
  const generation = rows.filter(row => row[3]).length, modeled = rows.filter(row => row[5]).length
  const data_status_counts: Record<string, number> = {}
  for (const row of rows) data_status_counts[row[6]] = (data_status_counts[row[6]] || 0) + 1
  return { window, expected_observations: rows.length, generation_present: generation, merged_modeling_present: modeled, missing_plant_timestamp: data_status_counts.missing_plant_generation_timestamp || 0, missing_inverter_observation: data_status_counts.missing_inverter_generation_observation || 0, missing_weather_observation: data_status_counts.missing_weather_observation || 0, recorded_zero_generation: data_status_counts.recorded_zero_generation || 0, generation_coverage_pct: rows.length ? 100 * generation / rows.length : null, modeling_coverage_pct: rows.length ? 100 * modeled / rows.length : null, data_status_counts, artifact_provenance: provenance(catalog) }
}

async function availabilityGrid(catalog: DemoCatalog, params: URLSearchParams): Promise<AvailabilityGrid> {
  const window = windowFor(params, true, true), { limit, offset } = pagination(params, 100)
  const rows = filtered(await demoAvailability(), catalog, params, window.start, window.end_exclusive).sort(rowOrder)
  const items = rows.slice(offset, offset + limit).map(row => ({ timestamp: row[0], plant_id: row[1], inverter_id: row[2], generation_present: row[3], weather_present: row[4], merged_modeling_present: row[5], data_status: row[6], monitoring_status: row[7] }))
  return { window, items, total: rows.length, limit, offset, artifact_provenance: provenance(catalog) }
}

async function observationList(catalog: DemoCatalog, params: URLSearchParams): Promise<ObservationList> {
  const window = windowFor(params, true, true), { limit, offset } = pagination(params, 100)
  const signal = param(params, 'signal'), eligible = param(params, 'eligible')
  if (signal && !SIGNALS.includes(signal as typeof SIGNALS[number])) fail(422, 'UNKNOWN_SIGNAL', 'Unknown monitoring signal')
  const index = signal === 'statistical_deviation' ? 14 : signal === 'reference_gap' ? 15 : 16
  const rows = filtered(await demoObservations(), catalog, params, window.start, window.end_exclusive).filter(row => (!signal || row[index]) && (eligible === null || row[12] === (eligible === 'true'))).sort(rowOrder)
  const items = rows.slice(offset, offset + limit).map(row => ({ timestamp: row[0], plant_id: row[1], inverter_id: row[2], irradiation: row[3], actual_power: row[4], observed_prediction: row[5], reference_prediction: row[6], observed_residual: row[7], reference_residual: row[8], positive_reference_deficit: row[9], relative_reference_gap_pct: row[10], residual_threshold: row[11], monitoring_eligible: row[12], statistical_deviation: row[14], reference_gap: row[15], zero_output: row[16], persistent_event_membership: row[20] !== null || row[21] !== null || row[22] !== null, monitoring_status: row[17], observed_model_id: `DEMO_${row[18]}`, reference_model_id: `DEMO_${row[19]}` }))
  return { window, items, total: rows.length, limit, offset, artifact_provenance: provenance(catalog) }
}

async function comparison(catalog: DemoCatalog, params: URLSearchParams): Promise<ComparisonSeries> {
  const pid = plant(catalog, Number(param(params, 'plant_id'))), inv = param(params, 'inverter_id')
  inverter(catalog, pid, inv)
  const window = windowFor(params, true, true), { limit, offset } = pagination(params, 500)
  const resolution = param(params, 'resolution') || 'hour', aggregation = param(params, 'aggregation') || 'sum_reporting_inverters'
  if (!['15min', 'hour', 'day'].includes(resolution) || !['sum_reporting_inverters', 'mean_inverter'].includes(aggregation)) fail(422, 'INVALID_AGGREGATION', 'Unsupported resolution or aggregation')
  const all = await demoObservations(), grid = await demoAvailability()
  const source = all.filter(row => match(row, window.start, window.end_exclusive, pid, inv) && finite(row[4]) && finite(row[5]) && finite(row[6]))
  const possible = grid.filter(row => match(row, window.start, window.end_exclusive, pid, inv))
  const first = bucket(window.start, resolution)
  const step = resolution === 'day' ? 86400000 : resolution === 'hour' ? 3600000 : 900000
  const keys = slots(first, window.end_exclusive, step)
  const items = keys.slice(offset, offset + limit).map(timestamp => {
    const group = source.filter(row => bucket(row[0], resolution) === timestamp)
    const slotsInBucket = possible.filter(row => bucket(row[0], resolution) === timestamp)
    const reduce = (index: 4 | 5 | 6) => {
      if (!group.length) return null
      const perTime = new Map<string, number[]>()
      for (const row of group) { const values = perTime.get(row[0]) || []; values.push(row[index] as number); perTime.set(row[0], values) }
      const values = [...perTime.values()].map(v => aggregation === 'sum_reporting_inverters' ? sum(v) : mean(v))
      return resolution === '15min' ? values[0] : mean(values)
    }
    return { timestamp, actual_power: reduce(4), observed_prediction: reduce(5), reference_prediction: reduce(6), contributing_observations: group.length, possible_observations: slotsInBucket.length }
  })
  return { window, plant_id: pid, inverter_id: inv, resolution, aggregation, items, total: keys.length, limit, offset, eligible_observations: source.length, possible_observations: possible.length, population_rule: 'All three power series use rows with actual, observed-model and reference-model values; empty buckets are null. Inverter power is combined per timestamp before hourly or daily averaging.', artifact_provenance: provenance(catalog) }
}

async function modelObservations(catalog: DemoCatalog, modelId: string, params: URLSearchParams): Promise<ModelObservationSample> {
  const model = detail(catalog, modelId), requestedPartition = param(params, 'partition') || 'validation'
  if (requestedPartition !== 'train' && requestedPartition !== 'validation') fail(422, 'INVALID_PARTITION', 'Use train or validation; test is reserved')
  const partition = requestedPartition as 'train' | 'validation'
  if (!['simple_linear_regression', 'multiple_linear_regression'].includes(model.model_type)) fail(422, 'UNSUPPORTED_MODEL', 'Regression observations require a fitted regression')
  const { limit } = pagination(params, 300)
  const rows = (await demoRows(partition)).filter(row => row[1] === model.plant_id && model.ordered_features.every(feature => {
    const value = feature === 'IRRADIATION' ? row[4] : feature === 'AMBIENT_TEMPERATURE' ? row[5] : row[6]
    const bounds = model.training_feature_ranges[feature]
    return finite(value) && value >= bounds.min && value <= bounds.max
  }) && (model.training_objective !== 'operational_reference' || row[4] >= 0.01)).sort(rowOrder)
  const items = sample(rows, limit).map(row => {
    const raw = model.intercept + sum(model.ordered_features.map(feature => model.coefficients[feature] * (feature === 'IRRADIATION' ? row[4] : feature === 'AMBIENT_TEMPERATURE' ? row[5] : row[6])))
    return { timestamp: row[0], inverter_id: row[2], irradiation: row[4], actual_power: row[3], raw_prediction: raw, applied_prediction: Math.max(0, raw) }
  })
  return { model_id: modelId, plant_id: model.plant_id, source_partition: partition, evaluation_partition: partition === 'validation' ? 'validation' : null, items, sample_count: items.length, eligible_population_size: rows.length, sampling_method: 'Evenly spaced deterministic indices after timestamp and inverter ordering; no error- or output-based selection', eligibility_rule: 'Finite target and model features within recorded training feature ranges; operational-reference models additionally require their supported irradiation domain', artifact_provenance: provenance(catalog, partition, true) }
}

async function residuals(catalog: DemoCatalog, params: URLSearchParams): Promise<ResidualSample> {
  const pid = plant(catalog, Number(param(params, 'plant_id'))), inv = param(params, 'inverter_id')
  inverter(catalog, pid, inv)
  const window = windowFor(params, true, true), { limit } = pagination(params, 300)
  const requestedType = param(params, 'residual_type') || 'reference'
  if (requestedType !== 'observed' && requestedType !== 'reference') fail(422, 'INVALID_RESIDUAL_TYPE', 'Use observed or reference')
  const residual_type = requestedType as 'observed' | 'reference'
  const min = param(params, 'min_irradiation') === null ? null : Number(param(params, 'min_irradiation'))
  const max = param(params, 'max_irradiation') === null ? null : Number(param(params, 'max_irradiation'))
  if ((min !== null && (!finite(min) || min < 0)) || (max !== null && (!finite(max) || max < 0)) || (min !== null && max !== null && min > max)) fail(422, 'INVALID_IRRADIATION_RANGE', 'Irradiation range is invalid')
  const index = residual_type === 'observed' ? 7 : 8
  const rows = (await demoObservations()).filter(row => match(row, window.start, window.end_exclusive, pid, inv) && finite(row[index]) && (min === null || (row[3] !== null && row[3] >= min)) && (max === null || (row[3] !== null && row[3] <= max))).sort(rowOrder)
  const items = sample(rows, limit).map(row => ({ timestamp: row[0], inverter_id: row[2], irradiation: row[3], actual_power: row[4], predicted_power: residual_type === 'observed' ? row[5] : row[6], signed_residual: row[index] as number, positive_reference_deficit: residual_type === 'reference' ? row[9] : null, residual_threshold: residual_type === 'reference' ? row[11] : null, statistical_deviation: row[14], reference_gap: row[15], zero_output: row[16] }))
  return { window, plant_id: pid, inverter_id: inv, residual_type, items, sample_count: items.length, eligible_population_size: rows.length, sampling_method: 'Evenly spaced deterministic indices after timestamp and inverter ordering; no residual-based selection', artifact_provenance: provenance(catalog) }
}

async function energy(catalog: DemoCatalog, params: URLSearchParams): Promise<Energy> {
  const window = windowFor(params, true, true), pid = optionalPlant(catalog, params)
  const [allLedger, allObservations] = await Promise.all([demoLedger(), demoObservations()])
  const ledger = allLedger.filter(row => row[2] >= window.start && row[3] < window.end_exclusive)
  const observations = allObservations.filter(row => row[0] >= window.start && row[0] < window.end_exclusive)
  const slotCount = slots(window.start, window.end_exclusive).length
  const plants: PlantEnergy[] = (pid === null ? IDS : [pid]).map(current => {
    const rows = ledger.filter(row => row[0] === current)
    const eligible = new Set(observations.filter(row => row[1] === current && row[13]).map(row => `${row[2]}|${row[0]}`))
    const pairs = rows.filter(row => eligible.has(`${row[1]}|${row[2]}`) && eligible.has(`${row[1]}|${row[3]}`)).length
    const expected = catalog.inverters[String(current)].total * Math.max(0, slotCount - 1)
    if (rows.length !== expected) fail(503, 'ARTIFACT_INVALID', 'Interval ledger does not match the fictional roster')
    const covered = rows.filter(row => row[4] === 'covered')
    const count = covered.length
    return { plant_id: current, status: count ? 'available' : 'unavailable_no_eligible_intervals', possible_inverter_intervals: expected, covered_inverter_intervals: count, excluded_inverter_intervals: expected - count, eligible_endpoint_pairs: pairs, expected_grid_coverage_pct: expected ? 100 * count / expected : null, eligible_endpoint_coverage_pct: pairs ? 100 * count / pairs : null, covered_inverter_hours: count * 0.25, excluded_inverter_hours: (expected - count) * 0.25, plant_clock_hours: Math.max(0, slotCount - 1) * 0.25, native_power_unit_hours: count ? sum(covered.map(row => row[5] || 0)) : null, statistical_flagged_native_power_unit_hours: count ? sum(covered.map(row => row[6] || 0)) : null, persistent_event_native_power_unit_hours: count ? sum(covered.map(row => row[7] || 0)) : null, unique_persistent_event_intervals: covered.filter(row => row[8]).length }
  })
  return { window, plants, combined_native_power_unit_hours: plants.length === 2 && plants.every(item => item.native_power_unit_hours !== null) ? sum(plants.map(item => item.native_power_unit_hours as number)) : null, combined_native_units_are_physically_comparable: false, scientific_limitations: ['Plant native scales are unverified; combined native totals are bookkeeping only.', 'Statistical and persistent subsets overlap and must not be added.', ...catalog.dashboard.scientific_limitations], artifact_provenance: provenance(catalog) }
}

interface FinancialInput { mode?: string; conversion_kw_per_native_unit?: number | null; tariff_per_kwh?: number | null; currency?: string }

async function financial(catalog: DemoCatalog, body: Record<string, unknown>): Promise<Financial> {
  const ids = body.plant_ids === undefined ? IDS : body.plant_ids as number[]
  if (!Array.isArray(ids) || !ids.length || ids.length !== new Set(ids).size) fail(422, 'INVALID_PLANT_SELECTION', 'Select distinct supported plants')
  ids.forEach(pid => plant(catalog, pid))
  const rawScenarios = (body.scenarios || {}) as Record<string, FinancialInput>
  if (Object.keys(rawScenarios).some(key => !ids.includes(Number(key)))) fail(422, 'INVALID_SCENARIO', 'Scenario references an unselected plant')
  const params = new URLSearchParams({ start: typeof body.start === 'string' ? body.start : VALIDATION_START, end: typeof body.end === 'string' ? body.end : VALIDATION_END })
  const coverage = await energy(catalog, params)
  const selected = coverage.plants.filter(item => ids.includes(item.plant_id))
  const results = selected.map(item => {
    const scenario = rawScenarios[String(item.plant_id)] || {}, mode = scenario.mode || 'native'
    const currency = scenario.currency || 'INR', tariff = scenario.tariff_per_kwh ?? null
    if (!['native', 'watt', 'kilowatt', 'custom'].includes(mode) || !['INR', 'USD', 'EUR', 'GBP'].includes(currency) || (tariff !== null && (!finite(tariff) || tariff < 0)) || (mode !== 'custom' && scenario.conversion_kw_per_native_unit != null)) fail(422, 'INVALID_SCENARIO', 'Financial scenario is invalid')
    const factor = mode === 'native' ? null : mode === 'watt' ? 0.001 : mode === 'kilowatt' ? 1 : scenario.conversion_kw_per_native_unit ?? null
    if (mode === 'custom' && (!finite(factor) || factor <= 0)) fail(422, 'INVALID_SCENARIO', 'Custom conversion must be finite and positive')
    const native = item.native_power_unit_hours
    const kwh = native !== null && factor !== null ? native * factor : null
    const impact = kwh !== null && tariff !== null ? kwh * tariff : null
    if ((kwh !== null && !finite(kwh)) || (impact !== null && !finite(impact))) fail(422, 'INVALID_SCENARIO', 'Financial arithmetic is non-finite')
    return { plant_id: item.plant_id, mode, native_power_unit_hours: native, effective_conversion_kw_per_native_unit: factor, estimated_kwh: kwh, hypothetical_financial_impact: impact, tariff_per_kwh: tariff, currency, status: native === null ? 'unavailable_no_eligible_intervals' : factor === null ? 'native_only' : tariff === null ? 'energy_only_tariff_unspecified' : 'hypothetical_scenario', coverage: item }
  })
  const compatible = selected.length === 2 && results.every(item => item.estimated_kwh !== null) && new Set(results.map(item => item.currency)).size === 1 && new Set(results.map(item => item.tariff_per_kwh)).size === 1
  const combined = compatible ? { status: results[0].tariff_per_kwh === null ? 'energy_only_tariff_unspecified' : 'hypothetical_scenario', estimated_kwh: sum(results.map(item => item.estimated_kwh as number)), hypothetical_financial_impact: results[0].tariff_per_kwh === null ? null : sum(results.map(item => item.hypothetical_financial_impact as number)), currency: results[0].currency, tariff_per_kwh: results[0].tariff_per_kwh } : { status: 'unavailable_missing_or_incompatible_assumptions', estimated_kwh: null, hypothetical_financial_impact: null, currency: null, tariff_per_kwh: null }
  return { window: coverage.window, plants: results, combined, artifact_provenance: provenance(catalog), scientific_limitations: ['Unit conversion and tariffs are hypothetical, not verified plant facts.', 'No annual extrapolation or verified financial loss is provided.', ...catalog.dashboard.scientific_limitations], scenario_assumptions_are_hypothetical: true } as Financial
}

/** Resolve a `/api/v1` request without any Python service or network API. */
export async function staticRequest<T>(path: string, options: { method?: 'GET' | 'POST'; body?: unknown; signal?: AbortSignal } = {}): Promise<T> {
  if (options.signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  const url = new URL(path, 'https://demo.invalid'), route = url.pathname, params = url.searchParams
  const catalog = await demoCatalog()
  let result: unknown
  const body = (options.body || {}) as Record<string, unknown>
  const modelObservationsMatch = route.match(/^\/models\/([^/]+)\/observations$/)
  const modelMatch = route.match(/^\/models\/([^/]+)$/)
  const plantInvertersMatch = route.match(/^\/plants\/(\d+)\/inverters$/)
  const plantMatch = route.match(/^\/plants\/(\d+)$/)
  if (route === '/health') result = { status: 'ok', service: 'SolarGuard AI browser demonstration', version: '1.0.0-rc.1-static', environment: 'static_demo', timestamp_utc: new Date().toISOString() }
  else if (route === '/readiness') result = { status: 'ready', checks: [{ name: 'synthetic_static_assets', status: 'valid', code: null }] }
  else if (route === '/dashboard/overview') result = catalog.dashboard as Dashboard
  else if (route === '/plants') result = catalog.plants as PlantList
  else if (plantInvertersMatch) {
    const pid = plant(catalog, Number(plantInvertersMatch[1])), { limit, offset } = pagination(params, 50)
    const base = catalog.inverters[String(pid)]
    result = { ...base, items: base.items.slice(offset, offset + limit), limit, offset } as InverterList
  } else if (plantMatch) {
    const pid = plant(catalog, Number(plantMatch[1]))
    result = { ...catalog.plants.items.find(item => item.plant_id === pid), artifact_provenance: provenance(catalog) }
  } else if (route === '/models') {
    const pid = optionalPlant(catalog, params)
    const items = catalog.models.items.filter(item => pid === null || item.plant_id === pid)
    result = { ...catalog.models, items, count: items.length } as ModelList
  } else if (modelObservationsMatch) result = await modelObservations(catalog, modelObservationsMatch[1], params)
  else if (modelMatch) result = detail(catalog, modelMatch[1]) as ModelDetail
  else if (route === '/predict') result = prediction(catalog, body, false)
  else if (route === '/predict/batch') result = prediction(catalog, body, true)
  else if (route === '/generation/timeseries') result = await timeseries(catalog, params)
  else if (route === '/monitoring/summary') result = await monitoring(catalog, params)
  else if (route === '/monitoring/events') result = await events(catalog, params)
  else if (route === '/monitoring/availability') result = await availability(catalog, params)
  else if (route === '/analytics/energy') result = await energy(catalog, params)
  else if (route === '/analytics/financial') result = await financial(catalog, body)
  else if (route === '/simulator') result = simulator(catalog, body)
  else if (route === '/dataset/summary') result = catalog.dataset as Dataset
  else if (route === '/monitoring/observations') result = await observationList(catalog, params)
  else if (route === '/monitoring/timeseries') result = await comparison(catalog, params)
  else if (route === '/monitoring/residuals') result = await residuals(catalog, params)
  else if (route === '/monitoring/calibration') {
    const pid = optionalPlant(catalog, params)
    result = catalog.calibration[pid === null ? 'all' : String(pid)] as CalibrationExplorer
  } else if (route === '/monitoring/availability-grid') result = await availabilityGrid(catalog, params)
  else fail(404, 'NOT_FOUND', 'Unknown browser demonstration operation')
  if (options.signal?.aborted) throw new DOMException('Aborted', 'AbortError')
  return result as T
}
