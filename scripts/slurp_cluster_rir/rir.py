"""Rectangular specular image sources, common frequency-independent reflection."""
import numpy as np,json,hashlib
from pathlib import Path
from scipy.optimize import brentq
fs=16000
room=np.array([7.3,5.1,3.4])
mic=np.array([4.75,3.19,1.38])
src=np.array([2.12,1.73,1.62])
speed=343.
direct=np.linalg.norm(mic-src)
V=room.prod()
S=2*V*sum(1/room)
radius=speed*1.15+direct
def images():
 # Integer index k enumerates the mirrored cells along one axis.
 axes=[]
 for L,x,m in zip(room,src,mic):
    a=int(np.ceil(radius/L))+1
    k=np.arange(-a,a+1)
    axes.append(((k*L+np.where(k%2,L-x,x)-m)**2,np.abs(k)))
 (x,i),(y,j),(z,k)=axes
 r=np.sqrt(x[:,None,None]+y[None,:,None]+z)
 order=i[:,None,None]+j[None,:,None]+k
 ok=r<radius
 return r[ok],order[ok]
def decay(h):
 en=np.cumsum(h[::-1]**2)[::-1]
 db=10*np.log10(np.maximum(en/en[0],1e-30))
 mask=(db<=-5)&(db>=-35)
 t=np.flatnonzero(mask)/fs
 b,a=np.polyfit(t,db[mask],1)
 return -60/b,1-((db[mask]-a-b*t)**2).sum()/((db[mask]-db[mask].mean())**2).sum()
if __name__=='__main__':
 r,order=images()
 tau=np.maximum(0,(r-direct)*fs/speed)
 ix=tau.astype(int)
 frac=tau-ix
 def build(absorption):
    amp=direct/r*np.power(1-absorption,order*.5)
    return np.bincount(ix,weights=(1-frac)*amp,minlength=18401)+np.bincount(ix+1,weights=frac*amp,minlength=18401)
 rows=[]
 for k,target in enumerate([0,.3,.6,.9]):
    if k:
        nominal=.161*V/(S*target)
        a=brentq(lambda a:decay(build(a))[0]-target,.03,min(.99,nominal*1.6),xtol=1e-7)
        h=build(a)
        measured,r2=decay(h)
        assert abs(measured-target)<.03
    else:
        h=np.ones(1)
        measured=0.
        nominal=a=r2=None
    p=Path(f'data/rir{k}.npy')
    np.save(p,h)
    rows.append(dict(target=target,schroeder_T30x2_s=measured,r_squared=r2,sabine_start=nominal,absorption=a,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
    print(k,measured,r2,a,flush=True)
 json.dump(dict(method='simulated specular shoebox, linear fractional delays, aligned direct path, T30 regression (-5 to -35 dB), zero by convention for identity',room_m=room.tolist(),mic_m=mic.tolist(),source_m=src.tolist(),sound_speed=speed,fs=fs,images=len(r),conditions=rows),open('data/rir.json','w'),indent=2)
