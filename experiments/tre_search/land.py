"""Second half. Keep the scoop from a search result, then find motor targets from T1 on that catch the board, land on it and stay on.
usage: python land.py SCOOP.npz SEED MINUTES WORKERS [T1] [previous land result]"""
import sys, os, time
A=sys.argv[:]; sys.argv=['x']
import scoop as S, numpy as np, mujoco as mj
from multiprocessing import Pool
sys.argv=A
m=S.m; HZ,SUB=S.HZ,S.SUB; T1=float(A[5]) if len(A)>5 else .24; HOR=float(os.environ.get('HOR',1.3))
N1=round((S.LEAD+T1)*50); N2=round(HOR*50); act=np.array([i for i,n in enumerate(S.names) if any(k in n for k in('hip','knee','ankle','waist','shoulder'))]); KN=np.r_[np.arange(0,16,2),np.arange(16,N2+4,4)]; K=len(KN)
scale=np.array([.3 if any(k in S.names[i] for k in('hip','knee','ankle')) else .15 for i in act]); ride=S.q[-1]
_z=np.load(A[1]) if len(A)>1 else None; U1=None if _z is None else _z['u'] if 'u' in _z else S.targets(_z['x'])
def first():
    """The scoop, exactly as found, up to T1."""
    d=mj.MjData(m); d.qpos[:]=S.poses[S.first]; d.qpos[:7]=S.r['support_pose'][S.first]; mj.mj_differentiatePos(m,d.qvel,2/50,S.poses[S.first-1],S.poses[S.first+1]); d.qvel[:6]=0; d.joint('deck').qvel[0]=S.r['speed']
    for w in S.WHEELS: d.joint(w).qvel[0]=S.r['speed']/m.geom(w).size[0]
    Q=[]
    for k in range(N1):
        d.ctrl[:]=U1[k]; 
        for _ in range(32//SUB): mj.mj_step(m,d,nstep=SUB)
        Q.append(d.qpos.copy())
    return d,Q
SPEC=mj.mjtState.mjSTATE_INTEGRATION
def snap():
    d,_=first(); s=np.empty(mj.mj_stateSize(m,SPEC)); mj.mj_getState(m,d,s,SPEC); return s
def targets(x):
    t=np.arange(N2)/50; blend=np.clip((t-.12)/.5,0,1)[:,None]; blend=blend*blend*(3-2*blend)
    tail=np.vstack([U1[N1:],np.repeat(U1[-1:],max(0,N2-(len(U1)-N1)),0)])[:N2] if N1<len(U1) else np.repeat(U1[-1:],N2,0)
    u=(1-blend)*tail+blend*ride; D=x.reshape(K,-1)*scale; u=u.copy(); u[:,act]+=np.stack([np.interp(np.arange(N2),KN,c) for c in D.T],1); return np.clip(u,S.lo,S.hi)
pel=m.body('g1_pelvis').id
def run(x,start,keep=False):
    d=mj.MjData(m); mj.mj_setState(m,d,start,SPEC); U=targets(x); out=[]; Q=[]
    for k in range(N2):
        d.ctrl[:]=U[k]
        for _ in range(32//SUB):
            mj.mj_step(m,d,nstep=SUB); R=d.xmat[S.bd].reshape(3,3); on=[False,False]; low=fall=knee=False
            for a,b in d.contact.geom:
                if a==S.ground or b==S.ground:
                    o=b if a==S.ground else a; low|=S.board[o]; fall|=S.robot[o]
                elif (S.robot[a] and S.board[b]) or (S.robot[b] and S.board[a]):
                    g=a if S.robot[a] else b; knee|=g not in S.shoe[0] and g not in S.shoe[1]
                for i in(0,1): on[i]|=(a in S.shoe[i] and S.board[b]) or (b in S.shoe[i] and S.board[a])
            f=[R.T@(d.site_xpos[j]-d.xpos[S.bd]) for j in S.feet]; c=R.T@(d.subtree_com[pel]-d.xpos[S.bd])
            out.append((*f[0],*f[1],*on,low,fall,R[2,2],d.qpos[S.root+2],d.xmat[pel][8],c[0],c[1],*(d.qvel[S.v0:S.v0+2]-d.qvel[:2]),R[1,0],knee,d.qvel[0],*[(R.T@d.site_xmat[j].reshape(3,3))[2,2] for j in S.feet]))
        if keep: Q.append(d.qpos.copy())
        if fall and not keep: break
        if not np.isfinite(d.qpos).all(): return None,None
    return np.array(out,float),(np.array(Q),U)
def cost(x,start=None,full=False):
    o,_=run(x,START if start is None else start); 
    if o is None: return 1e3
    T=N2*(32//SUB); n=len(o); F,B=o[:,:3],o[:,3:6]; onF,onB,low,fall,up,pz,pu,cx,cy,vx,vy,yaw,knee,roll,flF,flB=o[:,6:].T; planted=lambda on,P,x0,fl: on*(abs(P[:,0]-x0)<.09)*(abs(P[:,1])<.055)*(fl>.93); gF,gB=planted(onF,F,.17,flF),planted(onB,B,-.195,flB); t=np.arange(n)*SUB/HZ
    late=t>.34; w=np.where(t>.2,1.,0.); p=lambda P,x0: np.minimum(np.linalg.norm((P-np.array([x0,0,.012]))*[.8,1,1],axis=1),1.)
    per=(5*p(F,.17)+7*p(B,-.195))*w+1.2*late*((1-gF)+(1-gB))+1.*w*((1-flF)+(1-flB))+4*knee+6*np.maximum(.35-roll,0)*(t>.36)+2*late*(1-low)+2*np.maximum(.95-pu,0)+3*np.maximum(.6-pz,0)+late*(4*np.maximum(abs(cy)-.02,0)+2*np.maximum(abs(cx)-.1,0)+.4*np.hypot(vx,vy))+2*(1-up)*late
    J=per.sum()/T+12*(T-n)/T+.01*(x**2).mean()                       # Every moment after a fall costs the most.
    if full: return round(J,3),dict(stayed_on_s=round(n*SUB/HZ,2),of=HOR,planted=round(float((gF*gB)[late].mean()),2) if late.any() else 0,slowest=round(float(roll[late].min()),2) if late.any() else 0,knee_on_board=round(float(knee[late].mean()),2) if late.any() else 0,end_com=[round(cx[-1],2),round(cy[-1],2)],pelvis=round(pz[-1],2),upright=round(pu[-1],2),speed=[round(vx[-1],2),round(vy[-1],2)],feet=[np.round(F[-1],2).tolist(),np.round(B[-1],2).tolist()])
    return J
START=None
def init(s,u): 
    global START,U1; START=s; U1=u
if __name__=='__main__':
    seed,minutes,workers=int(A[2]),float(A[3]),int(A[4]); START=snap(); rng=np.random.default_rng(seed); D=len(act); n=K*D; mu=np.zeros(n); old=np.load(A[6])['x'] if len(A)>6 else np.zeros(0); mu[:min(n,len(old))]=old[:n]; sd=np.ones(n)*float(os.environ.get('SD',.35 if len(A)>6 else .6)); best=(1e9,None); pop,el=int(os.environ.get('POPN',320)),int(os.environ.get('POPN',320))//8; t0=time.time(); it=0
    C=np.exp(-.5*(np.subtract.outer(KN,KN)/3.)**2)+1e-6*np.eye(K); Lc=np.linalg.cholesky(C); print('start',cost(mu,None,True),'dims',n,flush=True)
    with Pool(workers,initializer=init,initargs=(START,U1)) as p:
        while time.time()-t0<60*minutes:
            E=np.einsum('kj,njd->nkd',Lc,rng.normal(size=(pop,K,D))).reshape(pop,-1); X=np.clip(mu+sd*E,-4,4); X[0]=mu
            if best[1] is not None: X[1]=best[1]
            J=np.array(p.map(cost,list(X),chunksize=5)); o=np.argsort(J)[:el]
            if J[o[0]]<best[0]: best=(J[o[0]],X[o[0]].copy())
            w=np.log(el+.5)-np.log(np.arange(1,el+1)); w/=w.sum(); new=w@X[o]; mu=.2*mu+.8*new; sd=np.clip(.4*sd+.6*np.sqrt(w@(X[o]-new)**2)+.01,.03,1.); it+=1
            if it%5==0: print(it,round(time.time()-t0),'s',*cost(best[1],None,True),flush=True); np.savez(f'land_{seed}.npz',x=best[1],J=best[0],scoop=U1,T1=T1,HOR=HOR)
