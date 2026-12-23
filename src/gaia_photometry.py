"""Helpers for the Gaia G notebook. No file reads or prior spin parameters."""
import numpy as np
from astropy.coordinates import get_body_barycentric
from astropy.time import Time
from scipy.optimize import brentq, minimize
from scipy.signal import find_peaks


def unit(a):
    return a / np.linalg.norm(a, axis=1)[:, None]


def geometry(d, *, directions=False):
    """Approximate TDB emission days, phase in degrees and unit bisectors.

    Recover r*Delta from the archive reduction and solve for Delta along
    the observed ray. The positive main-belt solution is used for Fredschaaf.
    Gaia is at reception and the Sun at the retarded epoch. Astropy uses
    its built-in ephemeris. This is not an orbital fit.
    """
    rec = Time(2455197.5 + d.epoch.to_numpy(), format="jd", scale="tcb").tdb.jd
    ra, dec = np.radians(d.ra.to_numpy()), np.radians(d.dec.to_numpy())
    ray = np.column_stack([np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)])
    sat = d[["x_gaia", "y_gaia", "z_gaia"]].to_numpy()
    product = 10**((d.g_mag - d.g_mag_reduced).to_numpy()/5)
    delay = np.zeros(len(d))
    for _ in range(3):
        epoch = Time(rec - delay, format="jd", scale="tdb")
        sun = get_body_barycentric("sun", epoch, ephemeris="builtin").xyz.to_value("au").T
        offset = sat - sun
        dist = np.array([brentq(lambda s: s*np.linalg.norm(r+s*u)-k, 0, 10)
                         for r,u,k in zip(offset,ray,product)])
        delay = dist/173.1446327
    sunward = unit(-offset-dist[:,None]*ray)
    alpha = np.degrees(np.arccos(np.clip((-sunward*ray).sum(axis=1), -1, 1)))
    if directions:
        return rec-delay, alpha, sunward, -ray
    return rec-delay, alpha, unit(sunward-ray)


# Quadratic approximation to the brightness of a body with two similar halves.
# In a rotating frame use the squared projection along the pole and the
# cosine/sine quadrupole in the equatorial plane. The bisector approximates
# the effective viewing direction. No external pole, shape or period.
def columns(view,lon,lat,base):
    u=np.array([-np.sin(lon),np.cos(lon),0.])
    p=np.array([np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)])
    v=np.cross(p,u)
    return np.column_stack([base,(view@p)**2]), (view@u-1j*(view@v))**2

def scan(t,y,sig,base,view,mask,n=96,oversample=6):
    """Return refined fits, residuals and frequency grid in rotations per day."""
    def residual(z,mask):
        co=np.linalg.lstsq(z[mask]/sig[mask,None],y[mask]/sig[mask],rcond=None)[0]
        return y-z@co

    w=1/sig[mask]
    tt=t[mask]
    f=np.linspace(.24,6,int(np.ceil(5.76*2*np.ptp(tt)*oversample))+1)
    poles=[(i*2.399963229728653,np.arcsin((2*i+1)/n-1)) for i in range(n)]
    q=[]; amp=[]
    for lon,lat in poles:
        z,h=columns(view,lon,lat,base)
        q.append(np.linalg.qr(z[mask]*w[:,None])[0])
        amp.append(h[mask]*w)
    q=np.array(q)
    amp=np.array(amp)
    v=y[mask]*w
    r=v-(q@(q.transpose(0,2,1)@v)[...,None])[...,0]
    null=(r*r).sum(axis=1)
    basis=np.concatenate([(amp*r)[:,:,None],amp[:,:,None]*q],axis=-1).transpose(1,0,2).reshape(len(v),-1)
    norm=(abs(amp)**2).sum(axis=1)
    scores=np.empty(len(f)); best=np.empty(len(f),int)
    # Recover the two-by-two Gram matrix from the complex moments after
    # removing the phase law and the axial term separately for each pole.
    for start in range(0,len(f),1024):
        sl=slice(start,start+1024)
        e=np.exp(4j*np.pi*f[sl,None]*tt)
        tmp=(e@basis).reshape(len(e),n,1+q.shape[2])
        rhs=tmp[:,:,0]; proj=tmp[:,:,1:]
        tr=norm-(abs(proj)**2).sum(axis=2)
        diff=(e*e)@(amp*amp).T-(proj*proj).sum(axis=2)
        gain=2*(tr*abs(rhs)**2-(diff.conj()*rhs**2).real)/(tr**2-abs(diff)**2)
        ss=null-gain
        scores[sl]=ss.min(axis=1); best[sl]=ss.argmin(axis=1)
    def fit(params):
        freq,lon,lat=params
        z,h=columns(view,lon,lat,base)
        a=h*np.exp(4j*np.pi*freq*t)
        res=residual(np.column_stack([z,a.real,a.imag]),mask)
        return np.sum((res[mask]*w)**2),res
    peaks=find_peaks(-scores)[0]
    fits=[]
    for i in np.r_[peaks[np.argsort(scores[peaks])[:24]],0,len(f)-1]:
        lon,lat=poles[best[i]]
        np.testing.assert_allclose(fit((f[i],lon,lat))[0],scores[i],rtol=1e-7)
        def objective(par):
            return fit((f[i]+par[0]/np.ptp(tt),*par[1:]))[0]
        opt=minimize(objective,[0,lon,lat],method='L-BFGS-B',
                     bounds=[(max(-.2,(.24-f[i])*np.ptp(tt)),min(.2,(6-f[i])*np.ptp(tt))),(None,None),(None,None)])
        fits.append((opt.fun,f[i]+opt.x[0]/np.ptp(tt),*opt.x[1:]))
    fits.sort()
    score,freq,lon,lat=fits[0]
    return fits,fit((freq,lon,lat))[1],f,scores


def rotation_terms(t, view, base, fit):
    """Return the static design and first two projected spin harmonics."""
    _, frequency, lon, lat = fit
    pole = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    east = np.array([-np.sin(lon), np.cos(lon), 0.0])
    azimuth = np.arctan2(view @ np.cross(pole, east), view @ east)
    background, projection = columns(view, lon, lat, base)
    angle = 2*np.pi*frequency*t
    first = np.sqrt(np.abs(projection)) * np.exp(1j*(angle - azimuth))
    second = projection * np.exp(2j*angle)
    return background, first, second, azimuth
