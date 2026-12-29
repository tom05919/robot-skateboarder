"""Can the G1's own motors tre flip this board? Search small changes to the reference's motor targets, held for 20 ms each
as a policy would. The board is moved only by contact. One attempt starts 0.3 s before the pop, rolling, feet on."""
import sys, time, os
sys.path.insert(0,os.environ.get('ROOT',os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
import numpy as np, mujoco as mj
from multiprocessing import Pool
from src.g1 import build
from src.board import WHEELS
HZ=1600; SUB=8; LEAD=.30; AFTER=.76
r=dict(np.load(os.environ.get('ROOT',os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))+'/assets/tre.npz')); fps=50; pop=float(r['t_pop'])
m=build(HZ); bd=m.body('board').id; root=m.jnt_qposadr[m.body('g1_pelvis').jntadr[0]]; v0=m.body('g1_pelvis').dofadr[0]
adr=m.jnt_qposadr[m.actuator_trnid[:,0]]; dof=m.jnt_dofadr[m.actuator_trnid[:,0]]; lo,hi=m.actuator_ctrlrange.T
q=r['joint_pos']; poses=np.tile(m.qpos0,(len(q),1)); poses[:,root:root+3],poses[:,root+3:root+7],poses[:,adr]=r['root_pos'],r['root_quat'],q
first=round((pop-LEAD)*fps); N=round((LEAD+AFTER)*fps)
lagfix=-m.actuator_biasprm[:,2]/m.actuator_gainprm[:,0]; base=(q+np.gradient(q,1/fps,axis=0)*lagfix)[first:first+N]
names=[m.actuator(i).name for i in range(m.nu)]; act=np.array([i for i,n in enumerate(names) if any(k in n for k in('hip','knee','ankle','waist'))])
KN=np.arange(0,N+1,2); K=len(KN); scale=np.array([.15 if 'waist' in names[i] else (.45 if 'right' in names[i] else .26) for i in act])
ground,tail=m.geom('ground').id,m.geom('tail').id
feet=[m.site('g1_left_foot').id,m.site('g1_right_foot').id]
shoe=[{g for g in range(m.ngeom) if m.geom(g).name.startswith(f'g1_{s}_foot')} for s in('left','right')]
board=np.array([m.body_rootid[m.geom_bodyid[g]]==bd for g in range(m.ngeom)]); robot=np.array([m.body_rootid[m.geom_bodyid[g]]==m.body('g1_pelvis').id for g in range(m.ngeom)])
def targets(x):
    D=(x.reshape(K,-1)*scale); t=np.arange(N); off=np.stack([np.interp(t,KN,c) for c in D.T],1); u=base.copy(); u[:,act]+=off; return np.clip(u,lo,hi)
def roll(x,keep=False):
    d=mj.MjData(m); d.qpos[:]=poses[first]; d.qpos[:7]=r['support_pose'][first]; mj.mj_differentiatePos(m,d.qvel,2/fps,poses[first-1],poses[first+1]); d.qvel[:6]=0; d.joint('deck').qvel[0]=r['speed']
    for w in WHEELS: d.joint(w).qvel[0]=r['speed']/m.geom(w).size[0]
    U=targets(x); out=[]; Q=[]; head=0.; spin=flip=0.; strike=False; n=0
    for k in range(N):
        d.ctrl[:]=U[k]
        for s in range(32//SUB):
            mj.mj_step(m,d,nstep=SUB); R=d.xmat[bd].reshape(3,3); h=np.arctan2(R[1,0],R[0,0]); spin+=(h-head+np.pi)%(2*np.pi)-np.pi; head=h
            flip+=(d.qvel[3])*SUB/HZ
            g=d.contact.geom; on=[False,False]; low=False; fall=False
            for a,b in g:
                if a==ground or b==ground:
                    o=b if a==ground else a; strike|=o==tail; low|=board[o]; fall|=robot[o]
                for i in(0,1): on[i]|=(a in shoe[i] and board[b]) or (b in shoe[i] and board[a])
            f=[R.T@(d.site_xpos[j]-d.xpos[bd]) for j in feet]; P=d.xmat[m.body('g1_pelvis').id].reshape(3,3)
            out.append((d.time-LEAD,spin,flip,R[2,2],R[2,0],d.xpos[bd][2],*f[0],*f[1],d.qpos[root+2],P[2,2],strike,on[0],on[1],low,fall,d.qvel[2],*(d.subtree_com[m.body('g1_pelvis').id]-d.xpos[bd])[:2],*(d.qvel[v0:v0+2]-d.qvel[:2]),d.xpos[bd][2]+R[2]@np.array([-.355,0,.032]),*(d.subtree_com[m.body('g1_pelvis').id]-d.subtree_com[bd])[:2],R[2,1]))
        if keep: Q.append(d.qpos.copy())
        if not np.isfinite(d.qpos).all(): return (None,None)
    return np.array(out,float),(np.array(Q),U) if keep else None
_p=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'path.npz')); _k=_p['yaw']<-66
PY=-np.r_[0,-3,-20,-45,-65,_p['yaw'][_k],-360]; PN=np.r_[2,20,38,41,43,_p['nose'][_k],0]; PR=np.r_[0,-3,-4,-5,-6,np.maximum(_p['roll'][_k],-360),-360]; PW=float(os.environ.get('PATHW',6))
def path_error(o):
    '''How far the board strays from the skaters' path, with spin as the clock. 0 is on the path, 1 is far off or never gets there.'''
    yaw=np.degrees(o[:,1]); nose=np.degrees(np.arcsin(np.clip(o[:,4],-1,1))); rl=np.degrees(np.unwrap(np.arctan2(o[:,27],o[:,3]))); far=np.maximum.accumulate(-yaw); step=np.diff(far,prepend=0); on=(step>0)&(far>4)&(far<310)
    e=.5*np.minimum(((nose-np.interp(-yaw,PY,PN))/25)**2,1)+.5*np.minimum(((rl-np.interp(-yaw,PY,PR))/45)**2,1)
    return float((e*step)[on].sum()+(306-step[on].sum()))/306
W=2*np.pi; D=np.radians; SW=float(os.environ.get('SW',1.5))
def landed(o):
    """Pass or fail: full spin and flip, a tail pop, and at the end the wheels are down with both feet on the board and the rider up."""
    t,spin,flip,up=o[:,:4].T; pz,pu,_,onF,onB,low,fall=o[:,12:19].T; n=48  # The last 0.24 s.
    checks=dict(spin=abs(np.degrees(spin[-1])+360)<45,flip=abs(np.degrees(flip[-1])+360)<45,board_upright=up[-n:].min()>.9,both_feet_on=(onF*onB)[-n:].mean()>.9,wheels_down=low[-n:].mean()>.9,rider_up=pu[-1]>.85 and pz[-1]>.5,never_fell=not fall.any(),popped=bool(((o[:,24]<.006)&(low>0)).any()))
    return all(checks.values()),[k for k,v in checks.items() if not v]
def cost(x,full=False):
    o,_=roll(x)
    if o is None: return 1e3
    t,spin,flip,up,nose,z=o[:,:6].T; F=o[:,6:9]; B=o[:,9:12]; pz,pu,_s,onF,onB,low,fall=o[:,12:19].T; cx,cy,vx,vy=o[-1,20:24]; tip=o[:,24]; away=np.hypot(o[:,25]*.7,o[:,26])
    e=lambda a,free=0: np.minimum(np.maximum(abs(a)-free,0),W)/W
    near=lambda P,x0: np.minimum(np.linalg.norm(P-np.array([x0,0,.01]),axis=1),1.)
    # Takeoff is the start of the longest stretch with nothing of the board on the ground. The tail must hit within 0.1 s before it.
    air=np.flatnonzero(np.diff(np.r_[1,low,1].astype(int))); starts=[k for k in range(len(low)) if not low[k] and (k==0 or low[k-1])]; k0=max(starts,key=lambda k:(np.r_[low[k:],1].argmax())) if starts else len(low)-1
    w=slice(max(0,k0-20),k0+1); pop=np.clip((tip[w].min()-.004)/.06,0,1); hop=(np.r_[low[k0:],1].argmax())*SUB/HZ
    left=SW*e(spin+W,D(50))+(2-SW)*e(flip+W,D(70)); done=np.clip(1-left/1.2,0,1)
    c=5*left+done*(near(F,.17)+near(B,-.195))+2.4*(1-done)+3*np.maximum(.60-pz,0)+2*np.maximum(.9-pu,0)+3*(np.maximum.accumulate(fall)>0)+2.*np.minimum(away,1.5)
    ok=(t>.2)&(t<.64); i=np.flatnonzero(ok)[c[ok].argmin()]; g=done[i]
    end=2*(SW*e(spin[-1]+W)+(2-SW)*e(flip[-1]+W))+g*(1.*(1-up[-1])+1.5*(near(F[-1:],.17)[0]+near(B[-1:],-.195)[0])+2*(1-(onF*onB)[-24:].mean())+1*(1-low[-24:].mean()))+g*3*(near(F[-24:],.17).mean()+near(B[-24:],-.195).mean())+4*g*(fall[t>.3].mean()>0)*(.5+.5*min(1,fall[t>.3].mean()*2))+(1-g)*13+2*max(.9-pu[-1],0)+3*max(.55-pz[-1],0)+1.*min(away[-1],1.5)+.3*min(np.hypot(vx,vy),2.)
    # The rider's weight must travel with the board, or no landing can hold. Speeds of the center of mass over the board, m/s.
    j=min(i+8,len(o)-1); v=(o[j,25:27]-o[j-16,25:27])/(16*SUB/HZ); y=o[j,26]; drift=np.hypot(.6*v[0],v[1]); end+=g*(2.*min(drift,2.)+5*min(max(abs(y)-.04,0),.5))
    J=c[i]+end+PW*path_error(o)+5*pop**.5+4*max(.2-hop,0)+.004*(x**2).mean()
    if full: return round(J,2),dict(catch=round(t[i],3),spin=round(np.degrees(spin[i])),flip=round(np.degrees(flip[i])),up=round(up[i],2),tail_gap_mm=round(1000*tip[w].min()),air=round(hop,2),away=round(away[i],2),drift=round(drift,2),path=round(path_error(o),2),side=round(y,2)),dict(spin=round(np.degrees(spin[-1])),flip=round(np.degrees(flip[-1])),up=round(up[-1],2),feet=[bool(onF[-1]),bool(onB[-1])],pelvis=round(pz[-1],2),upright=round(pu[-1],2),away=round(away[-1],2),end_cost=round(end,2)),landed(o)
    return J
Ln=np.linalg.cholesky(np.exp(-.5*(np.subtract.outer(np.arange(K),np.arange(K))/1.2)**2)+1e-6*np.eye(K)); NOISE=float(os.environ.get('NOISE',.05)); REP=int(os.environ.get('REP',2))
def nudged(job):
    """Mean score of a plan over random small changes to every motor target. Lucky plans lose here."""
    x,seed=job; g=np.random.default_rng(seed); return float(np.mean([min(cost(x+NOISE*(Ln@g.normal(size=(K,len(act)))).ravel()),30.) for _ in range(REP)]))
def report(p,x,n=48,seed=12345):
    J=np.array(p.map(nudged1,[(x,seed+i) for i in range(n)])); return J
def nudged1(job):
    x,seed=job; g=np.random.default_rng(seed); z=x+NOISE*(Ln@g.normal(size=(K,len(act)))).ravel(); J,c,e,l=cost(z,True) if cost(z)<1e3 else (30.,dict(),dict(spin=0,flip=0),(False,['bad'])); f=l[1]
    return min(J,30.),abs(e['spin']+360)<45,abs(e['flip']+360)<45,'popped' not in f,'both_feet_on' not in f,l[0],e['spin'],e['flip']
if __name__=='__main__':
    seed,minutes,workers=int(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); rng=np.random.default_rng(seed); n=K*len(act); mu,sd=np.zeros(n),np.ones(n)*.7
    if len(sys.argv)<5 and os.path.exists('best_latest.npz'): sys.argv.append('best_latest.npz')
    if len(sys.argv)>4: x0=np.load(sys.argv[4])['x'].reshape(-1,len(act)); mu=np.vstack([x0,np.repeat(x0[-1:]*0,K-len(x0),0)]).ravel(); sd[:]=float(os.environ.get('SD',.4))
    best=(1e9,None); t0=time.time(); pop_n=int(os.environ.get("POPN",240)); elite=pop_n//6; it=0; keep=[]
    with Pool(workers) as p:
        while time.time()-t0<60*minutes:
            if it%8==0:
                r=report(p,mu); J=r[:,0].mean(); print(it,round(time.time()-t0),'s score',round(J,2),'| of',len(r),'nudged tries: spin ok',int(r[:,1].sum()),'flip ok',int(r[:,2].sum()),'popped',int(r[:,3].sum()),'feet on',int(r[:,4].sum()),'LANDED',int(r[:,5].sum()),'| spin',np.percentile(r[:,6],[10,50,90]).round(),'flip',np.percentile(r[:,7],[10,50,90]).round(),flush=True)
                if J<best[0]: best=(J,mu.copy()); np.savez(f'scoop_{seed}.npz',x=mu,J=J,landed=r[:,5].mean())
                if keep: np.savez(f'tries_{seed}.npz',x=np.concatenate(keep))
            E=(Ln@rng.normal(size=(pop_n,K,len(act)))).reshape(pop_n,-1); E[1::2]=-E[::2][:len(E[1::2])]; X=np.clip(mu+sd*E,-4,4)
            J=np.array(p.map(nudged,[(x,int(rng.integers(1<<31))) for x in X],chunksize=4)); o=np.argsort(J)[:elite]; keep.append(X[rng.choice(pop_n,30,False)].astype(np.float32))
            w=np.log(elite+.5)-np.log(np.arange(1,elite+1)); w/=w.sum(); new=w@X[o]; mu=.4*mu+.6*new; sd=np.clip(.6*sd+.4*np.sqrt(w@(X[o]-new)**2)+.01,.08,1.); it+=1
