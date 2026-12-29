"""Real time from physics. Horizontal body speed is steady, so distance travelled is the clock. Gravity checks it."""
import numpy as np
from scipy.interpolate import UnivariateSpline
z=np.load("d5/features.npz"); t,kp=z["t"],z["kp"]; k=(kp[...,2].min(1)>.3)&(t>.79); t,kp=t[k],kp[k]
P=lambda *j: kp[:,list(j),:2].mean(1)
def com():  # Standard body-segment weights
    s=.081*P(0,3,4)+.497*(.5*P(5,6)+.5*P(11,12))
    for sh,el,wr,hi,kn,an in((5,7,9,11,13,15),(6,8,10,12,14,16)):
        s+=.028*(P(sh)*.56+P(el)*.44)+.022*(P(el)*.4+P(wr)*.6)+.100*(P(hi)*.57+P(kn)*.43)+.061*(P(kn)*.4+P(an)*.6)
    return s/(.081+.497+2*(.028+.022+.1+.061))
c=com(); x,y=c.T
_,first=np.unique(np.round(x,1),return_index=True); first=np.sort(first)
sx=UnivariateSpline(t[first],x[first],k=3,s=len(first)*1.5)
grid=np.arange(t[0],t[-1],.01); X=np.maximum.accumulate(sx(grid)); rate=np.gradient(X,grid)
print("speed px/s by clip time:"," ".join(f"{a:.1f}:{rate[np.searchsorted(grid,a)]:.0f}" for a in np.arange(.8,6.6,.3)))
exit_v=(x[t>6.42][-1]-x[t>6.42][0])/(t[t>6.42][-1]-t[t>6.42][0]); print(f"speed at the very end of the clip {exit_v:.0f} px/s")
leg=np.maximum(*[np.linalg.norm(P(h)-P(n),axis=1)+np.linalg.norm(P(n)-P(a),axis=1) for h,n,a in((11,13,15),(12,14,16))])
ppm=np.percentile(leg,95)/.84; print(f"longest leg {np.percentile(leg,95):.0f} px, so about {ppm:.0f} px per metre (assuming a 0.84 m leg)")
for lo,hi in((4.0,5.8),(4.1,5.9),(4.2,6.0),(3.9,5.7)):
    m=(t>lo)&(t<hi); q=np.polyfit(sx(t[m]),y[m],2); V=np.sqrt(9.81*ppm/(2*q[0])); res=np.std(y[m]-np.polyval(q,sx(t[m])))
    print(f"flight {lo}-{hi}s: gravity says true speed is {V:.0f} px/s = {V/ppm:.1f} m/s (fit error {res:.1f} px), slowdown {V/((x[m][-1]-x[m][0])/(t[m][-1]-t[m][0])):.1f}x")
slow=(grid>1.5)&(grid<5.9); SLOWDOWN=8.0; V=SLOWDOWN*(X[slow][-1]-X[slow][0])/(grid[slow][-1]-grid[slow][0])
full=np.load("d5/features.npz")["t"]; tau=(np.interp(full,grid,X)-X[0])/V
print(f"using {SLOWDOWN:.0f}x, true rolling speed {V:.0f} px/s = {V/ppm:.1f} m/s. real length {tau[-1]:.2f} s; clip 1.1-6.15 s is really {np.interp(6.15,full,tau)-np.interp(1.1,full,tau):.2f} s")
np.savez("d5/clock.npz",tau=tau,first=int(np.searchsorted(full,grid[0])),V=V,ppm=ppm)
