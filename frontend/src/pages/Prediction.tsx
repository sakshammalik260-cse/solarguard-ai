import { useEffect, useRef, useState } from 'react'
import { get, post } from '../services/apiClient'
import { useResource } from '../hooks/useResource'
import type { BatchPrediction, ModelDetail, ModelList, Prediction } from '../types/api'
import { CurveChart } from '../components/charts'
import { FeatureControls, initialFeatures, regressionModels, validFeatures } from '../components/models'
import { Card, ErrorState, Field, Loading, PageHeading, ProvenancePanel, sameSnapshot, Stat } from '../components/ui'
import { modelLabel, number, plantLabel } from '../lib/format'

export default function Prediction() {
  const [plant,setPlant]=useState(4135001)
  const [modelId,setModelId]=useState('')
  const [values,setValues]=useState<Record<string,number>>({})
  const [sweep,setSweep]=useState('IRRADIATION')
  const [prediction,setPrediction]=useState<Prediction|null>(null)
  const [curve,setCurve]=useState<{x:number;raw:number;applied:number}[]>([])
  const [error,setError]=useState<Error|null>(null)
  const sequence=useRef(0)
  const models=useResource('prediction-models',signal=>get<ModelList>('/models',signal))
  const options=models.status==='ready'?regressionModels(models.data.items,plant):[]
  const chosen=modelId&&options.some(m=>m.model_id===modelId)?modelId:options[0]?.model_id
  const detail=useResource(`prediction-detail-${chosen}`,signal=>chosen?get<ModelDetail>(`/models/${chosen}`,signal):Promise.reject(new Error('No supported regression model')))
  const model=detail.status==='ready'?detail.data:undefined
  // A new model has a new feature contract and needs fresh supported defaults.
  // eslint-disable-next-line react-hooks/set-state-in-effect
  useEffect(()=>{ if(model){setValues(initialFeatures(model));setSweep(model.ordered_features[0]);setPrediction(null);setCurve([])} },[model])
  useEffect(()=>{
    if(!model||!validFeatures(model,values)) return
    const controller=new AbortController(), request=++sequence.current
    const timer=window.setTimeout(async()=>{
      try {
        const range=model.training_feature_ranges[sweep] || model.training_feature_ranges[model.ordered_features[0]]
        const rows=Array.from({length:41},(_,i)=>({...values,[sweep]:range.min+(range.max-range.min)*i/40}))
        const [single,batch]=await Promise.all([
          post<Prediction>('/predict',{plant_id:plant,model_id:model.model_id,features:values},controller.signal),
          post<BatchPrediction>('/predict/batch',{plant_id:plant,model_id:model.model_id,rows},controller.signal),
        ])
        if(controller.signal.aborted||request!==sequence.current) return
        if(!sameSnapshot(model,single,batch)) throw new Error('Artifact snapshot changed during inference.')
        setPrediction(single);setCurve(batch.items.map((item,i)=>({x:rows[i][sweep],raw:item.raw_prediction,applied:item.applied_prediction})));setError(null)
      } catch(e) { if(!controller.signal.aborted&&request===sequence.current) setError(e instanceof Error?e:new Error('Prediction failed')) }
    },280)
    return ()=>{window.clearTimeout(timer);controller.abort()}
  },[model,values,sweep,plant])
  return <><PageHeading eyebrow="INTELLIGENCE / REGRESSION INFERENCE" title="Prediction Lab" description="Explore fitted linear regression responses to supplied environmental conditions. These are contemporaneous model inputs, not future weather forecasts."/><div className="filters"><Field label="Plant"><select value={plant} onChange={e=>{setPlant(Number(e.target.value));setModelId('')}}><option value={4135001}>{plantLabel(4135001)}</option><option value={4136001}>{plantLabel(4136001)}</option></select></Field><Field label="Regression model"><select value={chosen||''} onChange={e=>setModelId(e.target.value)}>{options.map(m=><option key={m.model_id} value={m.model_id}>{modelLabel(m.model_id)} · {m.model_type.replaceAll('_',' ')} · {m.training_objective.replaceAll('_',' ')}</option>)}</select></Field></div>{models.status==='error'?<ErrorState error={models.error} retry={models.retry}/>:detail.status==='loading'?<Loading/>:detail.status==='error'?<ErrorState error={detail.error} retry={detail.retry}/>:model&&<><div className="content-grid"><Card eyebrow="INPUT CONTROLS" title={`${plantLabel(plant)} · ${model.model_type.replaceAll('_',' ')}`}><FeatureControls model={model} values={values} onChange={setValues}/>{!validFeatures(model,values)&&<p className="warning">All features must be finite and within their training ranges.</p>}<p className="hint">{model.training_objective.replaceAll('_',' ')} · training partition · {number(model.train_row_count)} rows.</p></Card><Card eyebrow="MODEL RESPONSE" title="Predicted inverter AC power">{error?<ErrorState error={error}/>:prediction?<><div className="grid-stats" style={{gridTemplateColumns:'repeat(2,minmax(0,1fr))'}}><Stat label="Raw regression" value={number(prediction.raw_prediction,3)} note="Native AC power"/><Stat label="Applied · clip zero" value={number(prediction.applied_prediction,3)} note="Native AC power" accent/></div><div className="metric-list"><div className="metric-row"><span>Policy</span><strong>{prediction.prediction_policy}</strong></div><div className="metric-row"><span>Applicability</span><strong>{prediction.applicability}</strong></div></div>{prediction.warnings.map(w=><p className="warning" key={w}>{w}</p>)}<ProvenancePanel provenance={prediction.artifact_provenance}/></>:<Loading label="Computing model response"/>}<div className="equation" style={{marginTop:15}}>{model.equation}</div></Card></div><Card eyebrow="PARAMETER SWEEP" title="Regression curve" action={model.ordered_features.length>1&&<Field label="Swept feature"><select value={sweep} onChange={e=>setSweep(e.target.value)}>{model.ordered_features.map(f=><option key={f} value={f}>{f.replaceAll('_',' ')}</option>)}</select></Field>}><CurveChart points={curve} selected={prediction?{x:values[sweep],applied:prediction.applied_prediction}:undefined}/><p className="hint">Other features remain fixed at the displayed inputs. Curves use bounded batch inference and show raw versus applied predictions; they are not measured observations.</p></Card><ProvenancePanel provenance={model.artifact_provenance}/></>}
  </>
}
