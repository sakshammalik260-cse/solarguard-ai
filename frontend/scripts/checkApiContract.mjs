import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import ts from 'typescript'

const frontend = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const root = resolve(frontend, '..')
const python = process.platform === 'win32' ? join(root, '.venv', 'Scripts', 'python.exe') : join(root, '.venv', 'bin', 'python')
const code = 'import json; from app.main import create_app; print(json.dumps(create_app().openapi()))'
const document = JSON.parse(execFileSync(python, ['-c', code], { cwd: root, env: { ...process.env, PYTHONPATH: join(root, 'backend') }, encoding: 'utf8' }))
if (document.info.version !== '0.7.0' || Object.keys(document.paths).length !== 24) throw new Error('Unexpected Phase 7 OpenAPI version or route count')

const mapping = {
  Provenance:'Provenance', Window:'Window', Health:'HealthResponse', Readiness:'ReadinessResponse', Plant:'Plant', PlantList:'PlantList', Inverter:'Inverter', InverterList:'InverterList', ModelSummary:'ModelSummary', ModelList:'ModelList', Metrics:'MetricSet', ModelDetail:'ModelDetail', Prediction:'PredictionResponse', BatchPrediction:'BatchPredictionResponse', TimePoint:'TimePoint', TimeSeries:'TimeSeriesResponse', Signals:'SignalCounts', MonitoringSummary:'MonitoringSummary', Event:'Event', EventList:'EventList', Availability:'AvailabilitySummary', PlantEnergy:'PlantEnergy', Energy:'EnergyResponse', Scenario:'ScenarioInput', FinancialResult:'FinancialResult', Financial:'FinancialResponse', Simulation:'SimulatorResponse', Dashboard:'DashboardResponse', Dataset:'DatasetResponse',
  MonitoringObservation:'MonitoringObservation', ObservationList:'ObservationList', ComparisonPoint:'ComparisonPoint', ComparisonSeries:'ComparisonSeries', ModelObservation:'ModelObservation', ModelObservationSample:'ModelObservationSample', ResidualPoint:'ResidualPoint', ResidualSample:'ResidualSample', CalibrationThreshold:'CalibrationThreshold', ThresholdSensitivity:'ThresholdSensitivity', PersistenceSensitivity:'PersistenceSensitivity', CalibrationExplorer:'CalibrationExplorer', AvailabilitySlot:'AvailabilitySlot', AvailabilityGrid:'AvailabilityGrid',
}
const source = ts.createSourceFile('api.ts', readFileSync(join(frontend, 'src', 'types', 'api.ts'), 'utf8'), ts.ScriptTarget.Latest, true, ts.ScriptKind.TS)
let checked = 0
for (const node of source.statements) {
  if (!ts.isInterfaceDeclaration(node) || !(node.name.text in mapping)) continue
  const name = mapping[node.name.text]
  const schema = document.components.schemas[name]
  if (!schema) throw new Error(`Missing OpenAPI schema ${name}`)
  const properties = schema.properties || {}
  for (const member of node.members) {
    if (!member.name) continue
    const field = member.name.getText(source)
    if (!(field in properties)) throw new Error(`${node.name.text}.${field} is absent from ${name}`)
    checked++
  }
}
if (checked < 150) throw new Error(`Insufficient contract coverage: ${checked} fields`)
console.log(`OpenAPI ${document.info.version}: ${Object.keys(document.paths).length} routes; ${checked} declared response fields verified`)
