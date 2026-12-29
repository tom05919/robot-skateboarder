"""Join clip 5 (crouch, pop) and mirrored clip 3 (flight, landing, ride away) into one human ollie. World: X travel, Z up, regular stance facing -Y."""
import sys, os, numpy as np
sys.argv=["motion.py"]; import os; HERE = os.path.dirname(os.path.abspath(__file__)); __file__ = os.path.join(HERE, "motion.py"); exec(open(__file__).read().split("def load():")[0]); os.chdir(ROOT)
from scipy.spatial.transform import Rotation as Ro, Slerp
from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
sys.path.insert(0,HERE); from measure import clip5, clip3
os.chdir(ROOT+"/GVHMR"); body=make_smplx("supermotion"); os.chdir(ROOT)
PAR=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]; SWAP=[0,2,1,3,5,4,6,8,7,9,11,10,12,14,13,15,17,16,19,18,21,20]
def person(d, mirror):
    m=np.load(d+"/motion.npz"); T=m["time"]; n=len(T)
    Rcam=Ro.from_rotvec(m["orient"]); Rw=Ro.from_rotvec(m["world_orient"])
    up=(Rw*Rcam.inv()).inv().apply([0,1,0]).mean(0); up/=np.linalg.norm(up)              # gravity direction seen by the still camera
    x=np.array([1.,0,0]); x-=up*(x@up); x/=np.linalg.norm(x); y=np.cross(up,x); C=np.stack([x,y,up])     # camera to world
    print(d,"camera pitch",np.degrees(np.arcsin(-up[2])).round(1),"roll",np.degrees(np.arctan2(up[0],-up[1])).round(1))
    with torch.no_grad(): J=body(body_pose=torch.tensor(m["body_pose"]).float(),betas=torch.tensor(np.repeat(m["betas"].mean(0)[None],n,0)).float(),global_orient=torch.tensor(m["orient"]).float(),transl=torch.zeros(n,3)).joints[:,:22].numpy()
    local=Ro.from_rotvec(m["body_pose"].reshape(-1,3)).as_matrix().reshape(n,21,3,3); G=[C@Rcam.as_matrix()]
    for j in range(1,22): G.append(G[PAR[j]]@local[:,j-1])
    G=np.stack(G,1); J=J@C.T
    if mirror:
        M=np.diag([1.,-1,1]); B=np.diag([-1.,1,1]); J=(J@M)[:,SWAP]; G=(M@G@B)[:,SWAP]
    J=J-J[:,[1,2]].mean(1,keepdims=True)
    # Average the staggered runs and remove jitter: local quadratic fit in real time, 60 ms window.
    grid=np.arange(T[0],T[-1],.005); w=np.exp(-.5*((grid[:,None]-T[None])/.018)**2); X=np.stack([np.ones_like(T),T,T*T],1); out=[]
    F=np.concatenate([J.reshape(n,-1),G.reshape(n,-1)],1)
    for i,g in enumerate(grid):
        Wt=w[i][:,None]; A=X-[0,0,0]; D=np.stack([np.ones_like(T),T-g,(T-g)**2],1); out.append(np.linalg.solve(D.T@(Wt*D)+1e-9*np.eye(3),D.T@(Wt*F))[0])
    out=np.array(out); U,_,Vt=np.linalg.svd(out[:,66:].reshape(-1,22,3,3)); return grid,out[:,:66].reshape(-1,22,3),U@Vt
def curves(c,t0,keys):
    s=c["tau"]-t0; o={}
    for k in keys:
        v=c[k] if c[k].ndim==2 else c[k][:,None]; _,u=np.unique(s,return_index=True); o[k]=(s[u],v[u])
    return o
KEYS=("pitch","rear","front","Ftoe","Fheel","Fank","Rtoe","Rheel","Rank","hip","ankF","ankR")
a,b=curves(clip5(),.395,KEYS),curves(clip3(),0.,KEYS); S=np.arange(-.390,.905,.005); mix=np.clip((S+.01)/.05,0,1); mix=mix*mix*(3-2*mix); out={"time":S}
def smooth(s,v,g,h):   # Local straight-line fit, so slopes at the pop survive
    r=[]
    for x in g:
        w=np.exp(-.5*((s-x)/h)**2)+1e-12; D=np.stack([np.ones_like(s),s-x],1); r.append(np.linalg.solve(D.T@(w[:,None]*D)+1e-9*np.eye(2),D.T@(w[:,None]*v))[0])
    return np.array(r)
for k in KEYS:
    h=.006 if k in("pitch","rear","front") else .014; va=smooth(*a[k],np.minimum(S,.2),h); vb=smooth(*b[k],np.maximum(S,0),h); out[k]=(1-mix)[:,None]*va+mix[:,None]*vb
g5,J5,G5=person("d5",False); g3,J3,G3=person("d3",True); s5,s3=g5-.395,g3
ip=lambda g,v,x: interp1d(g,v,axis=0,bounds_error=False,fill_value=(v[0],v[-1]))(x)
mb=np.clip((S+.02)/.10,0,1); mb=(mb*mb*(3-2*mb))[:,None,None]
out["joints"]=(1-mb)*ip(s5,J5,S)+mb*ip(s3,J3,S); R=(1-mb[...,None])*ip(s5,G5,S)+mb[...,None]*ip(s3,G3,S); U,_,Vt=np.linalg.svd(R); out["rot"]=U@Vt
gap=np.linalg.norm(ip(s5,J5,np.array([.03]))-ip(s3,J3,np.array([.03])),axis=-1)[0]; print("pose difference between skaters at the join, cm:",dict(zip(("knees","ankles","shoulders","elbows","wrists"),[round(100*gap[list(p)].mean(),0) for p in((4,5),(7,8),(16,17),(18,19),(20,21))])))
J=out["joints"]; leg=np.linalg.norm(J[:,4]-J[:,1],axis=1)+np.linalg.norm(J[:,7]-J[:,4],axis=1); print("human leg",leg.mean().round(3)); face=out["rot"][:,0,:,2]; print("pelvis facing (should be about -Y):",face[::60].round(2).tolist())
np.savez_compressed("../../assets/human_ollie.npz",**out)
