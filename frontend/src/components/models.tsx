import type { ModelDetail, ModelSummary } from '../types/api'
import { Field } from './ui'
import { number } from '../lib/format'

// eslint-disable-next-line react-refresh/only-export-components
export function regressionModels(items: ModelSummary[], plant: number) { return items.filter(m=>m.plant_id===plant && m.training_objective!=='baseline') }
// eslint-disable-next-line react-refresh/only-export-components
export function initialFeatures(model: ModelDetail): Record<string,number> { return Object.fromEntries(model.ordered_features.map(feature=>{ const range=model.training_feature_ranges[feature]; return [feature,(range.min+range.max)/2] })) }
// eslint-disable-next-line react-refresh/only-export-components
export function validFeatures(model: ModelDetail, values: Record<string,number>) { return Object.keys(values).length===model.ordered_features.length && model.ordered_features.every(feature=>{ const value=values[feature], range=model.training_feature_ranges[feature]; return Number.isFinite(value) && value>=range.min && value<=range.max }) }
export function FeatureControls({ model, values, onChange }: { model: ModelDetail; values: Record<string,number>; onChange: (next:Record<string,number>)=>void }) {
  return <div className="stack">{model.ordered_features.map(feature=>{ const range=model.training_feature_ranges[feature], value=values[feature]??range.min; return <div key={feature} className="feature-control"><div className="metric-row"><span>{feature.replaceAll('_',' ')}</span><strong>{number(value,4)}</strong></div><div className="filters" style={{margin:0}}><Field label={`Adjust ${feature}`}><input aria-label={`${feature} slider`} type="range" min={range.min} max={range.max} step={(range.max-range.min)/1000||0.001} value={value} onChange={e=>onChange({...values,[feature]:Number(e.target.value)})}/></Field><Field label="Exact input"><input aria-label={`${feature} numeric input`} type="number" min={range.min} max={range.max} step="any" value={value} onChange={e=>onChange({...values,[feature]:Number(e.target.value)})}/></Field></div><small className="hint">Training support: {number(range.min,4)} to {number(range.max,4)} · dataset-native feature units</small></div>})}</div>
}
