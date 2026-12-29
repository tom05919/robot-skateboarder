"""Search the scoop as foot movements. Stage one: put the board on the skaters' path with the rider's weight over it. No landing yet.
usage: python feet.py SEED MINUTES WORKERS BASE.npz [PREVIOUS feet result]"""
import sys, os, time
A=sys.argv[:]; sys.argv=['x']
import scoop as S, numpy as np, mujoco as mj
from multiprocessing import Pool
sys.argv=A  # Worker processes start from these arguments too.
m=S.m; bx=np.load(A[4])['x'] if len(A)>4 else np.zeros(S.K*len(S.act))
BASE=S.targets(bx); pel=m.body('g1_pelvis').id
legs=[[i for i,n in enumerate(S.names) if s in n and any(k in n for k in('hip','knee','ankle'))] for s in('left','right')]; waist=[i for i,n in enumerate(S.names) if 'waist' in n]
T0,T1=-.20,.50; k0,k1=round((T0+S.LEAD)*50),round((T1+S.LEAD)*50); KN=np.arange(k0,k1+1,3); K=len(KN); D=15        # Two feet with 6 numbers each, three for the waist.
unit=np.tile([.05,.05,.05,.25,.35,.30],2); unit=np.r_[unit,.15,.10,.10]                                              # Metres and radians: along, across, up, roll, toe pitch, twist.
def maps():
    """How each leg's joints move its foot, along the base motion."""
    _,(Q,_)=S.roll(bx,True); d=mj.MjData(m); jp,jr=np.zeros((3,m.nv)),np.zeros((3,m.nv)); M=[]
    for q in Q:
        d.qpos[:]=q; mj.mj_kinematics(m,d); mj.mj_comPos(m,d); row=[]
        for f in(0,1):
            mj.mj_jacSite(m,d,jp,jr,S.feet[f]); R=d.site_xmat[S.feet[f]].reshape(3,3); c=S.dof[legs[f]]; J=np.vstack([jp[:,c],.12*(R.T@jr)[:,c]]); row.append(J.T@np.linalg.inv(J@J.T+4e-4*np.eye(6))@np.diag([1,1,1,.12,.12,.12]))
        M.append(row)
    return np.array(M)
MAP=maps()
def plan(x):
    P=x.reshape(K,D)*unit; t=np.arange(S.N); P=np.stack([np.interp(t,KN,c,left=0) for c in P.T],1); fade=np.clip((t-k0)/3+.34,0,1); P*=fade[:,None]; u=BASE.copy()
    for f in(0,1): u[:,legs[f]]+=np.clip(np.einsum('tij,tj->ti',MAP[:,f],P[:,6*f:6*f+6]),-.9,.9)
    u[:,waist]+=P[:,12:15]; return np.clip(u,S.lo,S.hi)
S.targets=lambda x: x if x.ndim==2 else plan(x)                                                                    # scoop.roll now plays foot plans.
PRESS=float(os.environ.get('PRESS',3))
def cost(x,full=False,u=None):
    o,_=S.roll(plan(x) if u is None else u)
    if o is None: return 30.
    t,spin,flip,up,nose,z=o[:,:6].T; F,B=o[:,6:9],o[:,9:12]; pz,pu,_,onF,onB,low,fall=o[:,12:19].T; tip=o[:,24]; dt=S.SUB/S.HZ
    starts=[k for k in range(len(low)) if not low[k] and (k==0 or low[k-1])]; k=max(starts,key=lambda k:(np.r_[low[k:],1].argmax())) if starts else len(low)-1; hop=np.r_[low[k:],1].argmax(); w=slice(max(0,k-20),k+1)
    pop=np.clip((tip[w].min()-.004)/.06,0,1); e=S.path_error(o); fly=min(k+max(hop,1),len(o)-1); mid=min(k+max(hop//2,1),len(o)-1)
    com=o[:,25:27]; v=(com[mid]-com[max(k,mid-10)])/max((mid-max(k,mid-10))*dt,dt); at=com[mid]+v*((fly-mid)*dt); yaw=np.degrees(spin)
    # Turning rates while the board flies free: one flip should take as long as the rest of the spin.
    miss=np.hypot(max(abs(at[0]+.02)-.08,0),max(abs(at[1])-.03,0)); drift=np.hypot(.6*v[0],v[1]); early=np.clip((55+yaw[k])/55,0,1)     # Tail leaves the ground before 55 degrees of spin.
    press=1-min((tip[w]<.0065).sum(),4)/4                                                                          # A real pop holds the tail down for 20 ms, not a graze.
    J=8*e+3*pop**.5+PRESS*press+5*max(.30-hop*dt,0)/.30+4*min(miss,1.)+1.5*min(drift,2.)+1.*early+3*max(.9-pu[fly],0)+3*max(.55-pz[fly],0)+3*(fall[:fly].any())+.006*(x**2).mean()
    if full: return J,dict(path=round(e,2),spin=round(yaw[fly]),flip=round(np.degrees(flip[fly])),up=round(up[fly],2),yaw_at_takeoff=round(yaw[k]),tail_mm=round(1000*tip[w].min()),tail_down_ms=round(1000*dt*(tip[w]<.0065).sum()),air=round(hop*dt,2),miss=round(miss,2),drift=round(drift,2),pelvis=round(pz[fly],2))
    return J
NOISE=float(os.environ.get('NOISE',.05)); REP=int(os.environ.get('REP',2)); L0=S.Ln
def shaken(x,g):
    """The same small random changes to every motor target as before, so results compare."""
    j=np.zeros((S.N,m.nu)); E=NOISE*(L0@g.normal(size=(S.K,len(S.act))))*S.scale; j[:,S.act]=np.stack([np.interp(np.arange(S.N),S.KN,c) for c in E.T],1); return np.clip(plan(x)+j,S.lo,S.hi)
def nudged(job):
    x,seed=job; g=np.random.default_rng(seed); return float(np.mean([min(cost(x,u=shaken(x,g)),30.) for _ in range(REP)]))
def one(job):
    x,seed=job; r=cost(x,True,shaken(x,np.random.default_rng(seed))); 
    if not isinstance(r,tuple): return 30.,0,0,0,0,1.,9.
    J,c=r; s,f=abs(c['spin']+360)<60,abs(c['flip']+360)<60; return J,s,f,c['tail_mm']<8,(s and f and c['up']>.6 and c['tail_mm']<8 and c['miss']<.08),c['path'],c['miss']
if __name__=='__main__':
    seed,minutes,workers=int(A[1]),float(A[2]),int(A[3]); rng=np.random.default_rng(seed); n=K*D; mu=np.load(A[5])['x'] if len(A)>5 else np.zeros(n); sd=np.ones(n)*float(os.environ.get('SD',.6)); pop=int(os.environ.get('POPN',300)); el=pop//6; t0=time.time(); it=0; best=1e9
    Lc=np.linalg.cholesky(np.exp(-.5*(np.subtract.outer(np.arange(K),np.arange(K))/1.)**2)+1e-6*np.eye(K)); print('dims',n,'start',cost(mu,True),flush=True)
    with Pool(workers) as p:
        while time.time()-t0<60*minutes:
            if it%8==0:
                r=np.array(p.map(one,[(mu,12345+i) for i in range(48)])); J=r[:,0].mean(); print(it,round(time.time()-t0),'s score',round(J,2),'| of 48 nudged: spin',int(r[:,1].sum()),'flip',int(r[:,2].sum()),'popped',int(r[:,3].sum()),'GOOD',int(r[:,4].sum()),'| path error',round(np.median(r[:,5]),2),'landing miss cm',round(100*np.median(r[:,6])),'| un-nudged',cost(mu,True)[1],flush=True)
                if J<best: best=J; np.savez(f'feet_{seed}.npz',x=mu,u=plan(mu),base=bx,J=J,good=r[:,4].mean())
            E=np.einsum('kj,njd->nkd',Lc,rng.normal(size=(pop//2,K,D))).reshape(pop//2,-1); X=np.clip(mu+sd*np.vstack([E,-E]),-3.5,3.5)
            J=np.array(p.map(nudged,[(x,int(rng.integers(1<<31))) for x in X],chunksize=4)); o=np.argsort(J)[:el]; w=np.log(el+.5)-np.log(np.arange(1,el+1)); w/=w.sum(); new=w@X[o]; mu=.35*mu+.65*new; sd=np.clip(.5*sd+.5*np.sqrt(w@(X[o]-new)**2)+.01,.08,1.); it+=1
