import { useState } from 'react'
import { Card, Field } from './ui'
import { number, percent } from '../lib/format'

export function MonitoringMathExample() {
  const [reference, setReference] = useState(600)
  const [actual, setActual] = useState([400, 420, 450])
  const [factor, setFactor] = useState(0.001)
  const [tariff, setTariff] = useState(8)
  const valid = [reference, ...actual, factor, tariff].every(Number.isFinite) && reference > 0 && actual.every(value => value >= 0) && factor > 0 && tariff >= 0
  const residuals = actual.map(value => value - reference)
  const deficits = actual.map(value => Math.max(0, reference - value))
  const gap = deficits.map(value => value / reference * 100)
  const persistent = gap.every(value => value >= 10)
  const native = (deficits[0] + deficits[1]) / 2 * .25 + (deficits[1] + deficits[2]) / 2 * .25
  return <Card eyebrow="ILLUSTRATIVE / INTERACTIVE TRANSFORMATION" title="Try the residual-to-scenario chain"><p className="warning">Educational numbers only — not solar observations or the calibrated Phase 4 monitoring rule. Here, three consecutive gaps of at least 10% demonstrate persistence conceptually.</p><div className="filters" style={{marginTop:18}}><Field label="Reference prediction · native units"><input type="number" min="0.001" step="any" value={reference} onChange={e=>setReference(Number(e.target.value))}/></Field>{actual.map((value,index)=><Field key={index} label={`Observed point ${index+1} · 15 min apart`}><input type="number" min="0" step="any" value={value} onChange={e=>setActual(old=>old.map((item,i)=>i===index?Number(e.target.value):item))}/></Field>)}<Field label="Assumed kW / native unit"><input type="number" min="0.000001" step="any" value={factor} onChange={e=>setFactor(Number(e.target.value))}/></Field><Field label="Hypothetical tariff / kWh"><input type="number" min="0" step="any" value={tariff} onChange={e=>setTariff(Number(e.target.value))}/></Field></div>{!valid?<p className="warning" role="alert">Use finite, nonnegative observations, a positive reference and conversion, and a nonnegative tariff.</p>:<div className="metric-list"><div className="metric-row"><span>Signed residuals · observed − reference</span><strong>{residuals.map(v=>number(v,2)).join(' / ')}</strong></div><div className="metric-row"><span>Positive reference deficits</span><strong>{deficits.map(v=>number(v,2)).join(' / ')}</strong></div><div className="metric-row"><span>Relative gaps</span><strong>{gap.map(v=>percent(v)).join(' / ')}</strong></div><div className="metric-row"><span>Illustrative three-point persistence</span><strong>{persistent?'Three supported gaps ≥10%':'Threshold sequence not met'}</strong></div><div className="metric-row"><span>Two trapezoidal intervals · 0.25 h each</span><strong>{number(native,3)} native unit-hours</strong></div><div className="metric-row"><span>Hypothetical physical energy</span><strong>{number(native*factor,3)} kWh</strong></div><div className="metric-row"><span>Hypothetical impact</span><strong>{number(native*factor*tariff,3)} currency units</strong></div></div>}<p className="hint">Actual monitoring also requires model support, irradiation eligibility, a calibrated residual threshold, exact continuity and signal-specific evidence. This demonstration assumes three supported adjacent observations.</p></Card>
}
