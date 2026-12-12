export interface Point { id: number; x: number; y: number }
export interface Fit { slope: number; intercept: number; sse: number; residuals: number[] }
export function fitOls(points: Point[]): Fit | null {
  if (points.length < 2 || points.some(p=>!Number.isFinite(p.x)||!Number.isFinite(p.y))) return null
  const xbar=points.reduce((a,p)=>a+p.x,0)/points.length, ybar=points.reduce((a,p)=>a+p.y,0)/points.length
  const xx=points.reduce((a,p)=>a+(p.x-xbar)**2,0)
  if (xx<=1e-12) return null
  const slope=points.reduce((a,p)=>a+(p.x-xbar)*(p.y-ybar),0)/xx
  const intercept=ybar-slope*xbar
  const residuals=points.map(p=>p.y-(intercept+slope*p.x))
  return {slope,intercept,residuals,sse:residuals.reduce((a,r)=>a+r*r,0)}
}
