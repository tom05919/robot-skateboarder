"""Play a scoop plus landing through the project's own trial loop and official scorer."""
import sys, os; A=sys.argv[:]; os.environ['HOR']=A[3] if len(A)>3 else '1.7'; sys.argv=['x',A[1]]+['0','0','0',A[4]] if len(A)>4 else ['x',A[1]]
import land as L, scoop as S, numpy as np, mujoco as mj
from multiprocessing import Pool
sys.argv=A
from types import SimpleNamespace
from src.ride import trial, HZ
from src.events import score, events, flight, turned
z=np.load(A[2]); L.T1=float(z['T1']); L.N1=round((S.LEAD+L.T1)*50); m=S.m
def full(x=z['x']): return np.vstack([L.U1[:L.N1],L.targets(x)])
def start(d,speed):
    mj.mj_resetData(m,d); d.qpos[:]=S.poses[S.first]; d.qpos[:7]=S.r['support_pose'][S.first]; mj.mj_differentiatePos(m,d.qvel,2/50,S.poses[S.first-1],S.poses[S.first+1]); d.qvel[:6]=0; d.joint('deck').qvel[0]=S.r['speed']
    for w in S.WHEELS: d.joint(w).qvel[0]=S.r['speed']/m.geom(w).size[0]
rider=SimpleNamespace(model=m,start=start,qadr=S.adr,board=S.bd,pelvis=L.pel,board_v=m.joint('deck').dofadr[0])
def play(U,sec=None):
    k=[0]
    def pi(d): u=U[min(k[0],len(U)-1)]; k[0]+=1; return u
    return trial(rider,pi,0.,sec or len(U)/50)
def nudge(a):
    s,late=a; g=np.random.default_rng(s); U=full(); j=np.zeros_like(U); E=.05*(S.Ln@g.normal(size=(S.K,len(S.act))))*S.scale; j[:,S.act]=np.stack([np.interp(np.arange(len(U)),np.linspace(0,len(U),S.K),c) for c in E.T],1); 
    if late: j[:L.N1]=0
    return score(play(np.clip(U+j,S.lo,S.hi)),'tre flip',1.)
if __name__=='__main__':
    U=full(); t=play(U); print('SCORE OVER 1 S OF RIDING:',score(t,'tre flip',1.)); a,b=flight(t); q=turned(t,max(0,a-480),min(b+160,len(t)-1)); print('spin',round(np.degrees(q[0])),'flip',round(np.degrees(q[1])),'airtime ms',round((b-a)*1000/HZ),'clearance cm',round(100*t.gap_m[a:b].max(),1),'max torque share',round(t.torque_share.max(),2),'recording after touchdown s',round((len(t)-b)/HZ,2)); print([(round(float(x)-S.LEAD,3),n) for x,n in events(t)][:16])
    tail=np.flatnonzero(t.tail_ground[:a+1]); print('tail on ground before takeoff ms',round(len(tail)*1000/HZ,1),'penetration mm',round(1000*t.penetration_m.max(),1))
    with Pool(8) as p: 
        r=p.map(nudge,[(i,False) for i in range(48)]); print('nudged everywhere:',{k:r.count(k) for k in set(r)}); r=p.map(nudge,[(i,True) for i in range(48)]); print('nudged only after the scoop:',{k:r.count(k) for k in set(r)})
