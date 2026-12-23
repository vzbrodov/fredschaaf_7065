"""Compare the two local MPC solutions and a static aspect term."""
import numpy as np
import mpc_view as m
from scipy.optimize import minimize

def test(label,train,w):
    z=m.X
    y=m.y
    test=~train & m.d.calibration.isin(m.d.calibration[train]).to_numpy()
    root=np.sqrt(w[train])
    a,b,c=m.b.T
    def score(x):
        co=np.linalg.lstsq(x[train]*root[:,None],y[train]*root,rcond=None)[0]
        res=y-x@co
        return w[train]@res[train]**2,w[test]@res[test]**2
    static=score(np.column_stack([z,a*a,b*b,a*b,a*c,b*c]))
    results=[label,train.sum(),test.sum(),w[test].sum(),*static]
    for center in [48.495,48.555]:
        # Independently scan each neighbourhood, including weak modes.
        u,s,_=np.linalg.svd(z[train]*root[:,None],full_matrices=False)
        q=u[:,s>s[0]*max(z.shape)*np.finfo(float).eps]
        v=y[train]*root
        v-=q@(q.T@v)
        def model(par,mask):
            f=24/center+par[0]/m.t.max()
            p,r=m.axes(*par[1:])
            h=(m.b[mask]@r)**2*np.exp(4j*np.pi*f*m.t[mask])
            return np.column_stack([(m.b[mask]@p)**2,h.real,h.imag])
        def objective(par):
            mat=model(par,train)*root[:,None]
            mat-=q@(q.T@mat)
            res=v-mat@np.linalg.lstsq(mat,v,rcond=None)[0]
            return res@res
        starts=[[k*2.399963229728653,np.arcsin((2*k+1)/64-1)] for k in range(64)]
        seeds=[]
        for s0 in [-.4,-.2,0,.2,.4]:
            pars=[[s0,*p] for p in starts]
            seeds.extend(sorted(pars,key=objective)[:4])
        best=min([minimize(objective,x,method='L-BFGS-B',bounds=[(-1.1,1.1),(None,None),(None,None)]) for x in seeds],key=lambda r:r.fun)
        period=24/(24/center+best.x[0]/m.t.max())
        scores=score(np.column_stack([z,model(best.x,m.allrows)]))
        np.testing.assert_allclose(scores[0],best.fun,rtol=1e-7)
        results.extend([period,*scores])
    return results
