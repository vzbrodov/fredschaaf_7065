"""MPC-only seasonal comparison in the article's 47.6–49.4 h interval."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import find_peaks
from archive_photometry import prepared,design,weights,Profile,frequencies,ranked_minima

out=Path('results/mpc_view')
out.mkdir(exist_ok=True,parents=True)
d=prepared('data/archive_photometry/mpc_photometry.csv')
t=d.time.to_numpy()
y=d.magnitude.to_numpy()
X=design(d)
def direction(prefix):
    return d[[prefix+'_'+i for i in 'xyz']].to_numpy()
sun,earth=direction('sun'),direction('observer')
np.testing.assert_allclose(np.rad2deg(np.arccos((sun*earth).sum(1))),d.phase_deg,atol=2e-6)
np.testing.assert_allclose(d.m_apparent_mag-5*np.log10(d.r_au*d.delta_au),y,atol=1e-8)
b=sun+earth
b/=np.linalg.norm(b,axis=1)[:,None]
freq=frequencies(47.6,49.4,t.max())
allrows=np.ones(len(t),bool)
def axes(lon,lat):
    p=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    u=np.array([-np.sin(lon),np.cos(lon),0.])
    return p,u-1j*np.cross(p,u)

def fit(train,w,n=96):
    # Project the time-independent calibration out of the normal equations.
    root=np.sqrt(w[train])
    z=X[train]*root[:,None]
    u,s,_=np.linalg.svd(z,full_matrices=False)
    q=u[:,s>s[0]*max(z.shape)*np.finfo(float).eps]
    v=y[train]*root
    v-=q@(q.T@v)
    bt=b[train]
    tt=t[train]
    def model(f,l,h):
        p,c=axes(l,h)
        a=(bt@c)**2*np.exp(4j*np.pi*f*tt)
        return np.column_stack([(bt@p)**2,a.real,a.imag])
    def loss(f,l,h):
        a=model(f,l,h)*root[:,None]
        a-=q@(q.T@a)
        r=v-a@np.linalg.lstsq(a,v,rcond=None)[0]
        return r@r
    # Factor the rotating quadratic into six direction products to share
    # the expensive Fourier transforms across trial poles.
    i,j=np.triu_indices(3)
    B=bt[:,i]*bt[:,j]*np.where(i==j,1,2)
    E=np.exp(4j*np.pi*freq[:,None]*tt)
    R=B*root[:,None]
    A=(E@(R[:,:,None]*q[:,None,:]).reshape(len(tt),-1)).reshape(len(freq),6,-1)
    Y=E@(R*v[:,None])
    H=E@(R[:,:,None]*R[:,None,:]).reshape(len(tt),36)
    J=(E*E)@(R[:,:,None]*R[:,None,:]).reshape(len(tt),36)
    poles=[]
    for k in range(n):
        l,h=k*2.399963229728653,np.arcsin((2*k+1)/n-1)
        p,c=axes(l,h)
        pc=p[i]*p[j]; cc=c[i]*c[j]
        axial=R@pc
        proj=q.T@axial
        axial-=q@proj
        length=np.linalg.norm(axial)
        axial/=length
        m=axial@v
        cross=A.transpose(0,2,1)@cc
        ax=(H@np.outer(cc,pc).ravel()-cross@proj)/length
        rhs=Y@cc-ax*m
        tr=np.sum(np.abs(R@cc)**2)-np.sum(abs(cross)**2,axis=1)-abs(ax)**2
        diff=J@np.outer(cc,cc).ravel()-np.sum(cross**2,axis=1)-ax**2
        ss=v@v-m*m-2*(tr*abs(rhs)**2-(diff.conj()*rhs**2).real)/(tr**2-abs(diff)**2)
        poles.append(ss)
    scores=np.array(poles)
    best=scores.min(axis=0)
    idx=find_peaks(-best)[0]
    candidates=[]
    for k in np.r_[idx[np.argsort(best[idx])[:12]],0,len(freq)-1]:
        for pole in np.argsort(scores[:,k])[:2]:
            l,h=pole*2.399963229728653,np.arcsin((2*pole+1)/n-1)
            np.testing.assert_allclose(loss(freq[k],l,h),scores[pole,k],rtol=1e-7)
            span=t.max()
            def objective(x):
                return loss(freq[k]+x[0]/span,x[1],x[2])
            bounds=[(max(-.2,(freq[0]-freq[k])*span),min(.2,(freq[-1]-freq[k])*span)),(None,None),(None,None)]
            opt=minimize(objective,[0,l,h],method='L-BFGS-B',bounds=bounds)
            candidates.append((opt.fun,freq[k]+opt.x[0]/span,*opt.x[1:]))
    score,f,l,h=min(candidates)
    p,c=axes(l,h)
    a=(b@c)**2*np.exp(4j*np.pi*f*t)
    full=np.column_stack([X,(b@p)**2,a.real,a.imag])
    res=y-full@np.linalg.lstsq(full[train]*root[:,None],y[train]*root,rcond=None)[0]
    np.testing.assert_allclose(score,w[train]@res[train]**2,rtol=1e-7)
    return 24/f,score,res,best

def run(label,season):
    w=weights(d,label)
    train=allrows if season<0 else (d.window!=season).to_numpy()
    test=~train & d.calibration.isin(d.calibration[train]).to_numpy()
    per,score,res,grid=fit(train,w)
    pr=Profile(d.loc[train],w[train],X[train])
    ss=pr.grid(freq)[:,1]
    s0,p0=ranked_minima(pr,freq,ss,(1,2))[0]
    co=pr.fit(24/p0,(1,2))[1]
    ph=2*np.pi*t*24/p0
    r0=y-np.column_stack([X,np.cos(ph),np.sin(ph),np.cos(2*ph),np.sin(2*ph)])@co
    if season<0:
        np.savez(out/('night.npz' if 'nights' in label else 'standard.npz'),period=24/freq,time=ss,view=grid)
    return [label,season,test.sum(),p0,per,s0,score,w[test].sum(),w[test]@r0[test]**2,w[test]@res[test]**2]
