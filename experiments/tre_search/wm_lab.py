"""Which way of training the world model best predicts the board during a tre flip scoop? No policy is trained here.

usage: python wm_lab.py OUT MINUTES_PER_MODEL
All models see scoops generated from the search's motions with random changes. The test uses other random changes.
"""
import sys, time, os, copy, json
sys.path.insert(0,os.environ['ROOT']); os.chdir(os.environ['ROOT'])
import numpy as np, torch, torch.nn.functional as F
import src.train.nets as nets
from src.train.body import Body, State, flat, unflat, DT, TAIL, FRONT, REAR, FLAGS
from src.train.ref import Ref
from src.train.task import Task
from src.train.sim import make_sim, sample_variants, SUBSTEPS
from src.train.rot import mm, tv, log
from src.g1 import build
import mujoco as mj
OUT,MIN=sys.argv[1],float(sys.argv[2]); dev='cuda:0'; torch.manual_seed(0); rng=np.random.default_rng(0)
torch.backends.cuda.matmul.allow_tf32=True
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE); sys.argv=['x']; import scoop as S
body=Body(dev); task=Task(body,Ref('runs/m3/ref/cue.npz',body)); W=2048; xi_all=sample_variants(128,0); sim=make_sim(body,W,xi_all,False); xi=task.context(sim.xi)
q0,al=body.q0,body.alpha; SUBS=4
def load(p,old=False):
    x=np.load(f'{HERE}/{p}')['x'].reshape(-1,len(S.act)); x=np.vstack([x,np.zeros((max(0,S.K-len(x)),len(S.act)))])[:S.K]
    return x*np.array([.12 if 'waist' in S.names[i] else .26 for i in S.act])/S.scale if old else x
centers=[np.zeros((S.K,len(S.act))),load('best_2.npz',True),load('best_3.npz'),load('best_4.npz')]
Lc=np.linalg.cholesky(np.exp(-.5*(np.subtract.outer(np.arange(S.K),np.arange(S.K))/1.2)**2)+1e-6*np.eye(S.K))
d=mj.MjData(S.m); d.qpos[:]=S.poses[S.first]; d.qpos[:7]=S.r['support_pose'][S.first]; mj.mj_differentiatePos(S.m,d.qvel,2/50,S.poses[S.first-1],S.poses[S.first+1]); d.qvel[:6]=0; d.joint('deck').qvel[0]=S.r['speed']
for w in S.WHEELS: d.joint(w).qvel[0]=S.r['speed']/S.m.geom(w).size[0]
Q0,V0=(torch.tensor(np.array(x),dtype=torch.float32,device=dev) for x in (d.qpos,d.qvel))
def plans(n,sd_lo,sd_hi,seed):
    g=np.random.default_rng(seed); sd=g.uniform(sd_lo,sd_hi,n)[:,None,None]; c=np.stack([centers[i] for i in g.integers(len(centers),size=n)])
    x=np.clip(c+sd*np.einsum('kj,njd->nkd',Lc,g.normal(size=(n,S.K,len(S.act)))),-4,4); U=np.stack([S.targets(v.ravel()) for v in x])
    a=(torch.tensor(U,dtype=torch.float32,device=dev)-q0)/al; return a
@torch.no_grad()
def play(a,noise,seed):
    """Roll out action plans (W,N,29). Records the state every 5 ms and which contacts happened in each 5 ms."""
    torch.manual_seed(seed); N=a.shape[1]; a=a+noise*torch.randn_like(a)
    sim.write(torch.ones(W,dtype=torch.bool,device=dev),Q0+0*sim.qpos,V0+.05*torch.randn_like(sim.qvel)); before=a[:,0]
    st=[flat(body.read(sim.qpos,sim.qvel)).clone()]; touch=[]; bef=[]
    for k in range(N):
        sim._t.copy_(task.target(a[:,k])); sim._b.copy_(task.target(before)); sim.tick.zero_(); bef.append(before)
        for _ in range(SUBS):
            with sim.wp.ScopedDevice(sim.device):
                sim.bits.zero_()
                for _ in range(SUBSTEPS//SUBS): sim.wp.capture_launch(sim.graph)
            st.append(flat(body.read(sim.qpos,sim.qvel)).clone()); touch.append(sim.flags.clone())
        before=a[:,k]
    st=torch.stack(st,1); ok=torch.cumprod((st.abs()<200).all(-1).float(),1)
    return dict(st=st,touch=torch.stack(touch,1),a=a,before=torch.stack(bef,1),ok=ok)
class Fine(nets.World):
    """Predicts 5 ms at a time, four times per control step, so a tail strike or a scoop is not squeezed into one jump."""
    @staticmethod
    def coast(s,v,w,qd,bv,bw,tqd):
        n=SUBSTEPS//SUBS; L=(n+1)/(2*n); h=DT/SUBS; a,b=h*(1-L),h*L
        return (tv(s.R,a*s.v+b*v),tv(s.R,a*s.w+b*w),a*s.qd+b*qd,tv(s.bR,a*s.bv+b*bv),tv(s.bR,a*s.bw+b*bw),a*s.tqd+b*tqd)
t0=time.time(); say=lambda *x: print(f'{(time.time()-t0)/60:5.1f} min',*x,flush=True)
B=int(os.environ.get('BATCHES',14)); wide=[play(plans(W,.05,.8,100+i),.1,i) for i in range(B)]; say('varied scoops recorded',B*W)
narrow=[play(plans(W,.0,.05,300+i),.1,50+i) for i in range(4)]; say('near-identical scoops recorded',4*W)
test=[play(plans(W,.05,.6,900+i),.05,90+i) for i in range(2)]
def pairs(seed):
    """Same scoop twice. From one moment around the pop, the second has its leg commands pushed for 80 ms."""
    a=plans(W,.05,.5,seed); g=torch.Generator(device=dev).manual_seed(seed); k0=torch.randint(12,26,(W,),device=dev,generator=g); push=.6*torch.randn(W,1,29,device=dev,generator=g); push[...,12:]=0
    t=torch.arange(a.shape[1],device=dev)[None]; b=a+push*((t>=k0[:,None])&(t<k0[:,None]+4))[...,None]; return play(a,0.,seed),play(b,0.,seed),k0
branch=[pairs(1900),pairs(1901)]; train_branch=[pairs(2900+i) for i in range(4)]; say('paired scoops recorded',12*W)
def stats(name,dd): 
    s=unflat(dd['st'][:,-1]); say(name,'share with the board fully airborne at some time', round(float((dd['touch'][...,[TAIL]].any(1)).float().mean()),2),'tail strikes')
stats('varied:',wide[0])
def step(net,fine,s,a,before,x):
    if not fine: 
        n,l=net(s,task.features(s),a,before,x); return n,l,[n]
    out=[]; L=[]
    for _ in range(SUBS): s,l=net(s,task.features(s),a,before,x); out.append(s); L.append(l)
    return s,torch.stack(L).amax(0),out
def batch(sets,n,K):
    D=sets[int(rng.integers(len(sets)))]; N=D['a'].shape[1]; w=torch.randint(W,(n,),device=dev); k=torch.randint(N-K+1,(n,),device=dev); return D,w,k
def fit(sets,fine=False,board=1.,paired=None,start=None,K=8,n=1024):
    net=(Fine if fine else nets.World)(task.feature_dim,xi.shape[-1],(1024,1024,1024)).to(dev)
    if start is not None: net.load_state_dict(start)
    sub=1 if fine else SUBS
    if board!=1:
        wgt=net.weight.clone(); wgt[70:82]*=board; net.weight.copy_(wgt/wgt.mean())
    with torch.no_grad():
        for D in sets[:6]:
            for k in range(0,D['a'].shape[1],2):
                for j in range(0,SUBS,sub):
                    i=k*SUBS+j; s,nx=unflat(D['st'][:,i]),unflat(D['st'][:,i+sub]); ok=(D['ok'][:,i+sub]>0)
                    net.in_norm.update(torch.cat((task.features(s),D['a'][:,k],D['before'][:,k],xi),-1),ok); net.out_norm.update(net.targets(s,nx),ok); net.move_norm.update(net.difference(s,nx),ok)
    opt=torch.optim.Adam(net.parameters(),4e-4,fused=True); T=time.time(); it=0; total=60*MIN
    while time.time()-T<total:
        for g in opt.param_groups: g['lr']=4e-4*(1-.95*min(1,(time.time()-T)/total))
        def go(D,w,k):
            s=unflat(D['st'][w,k*SUBS]); loss=0.; states=[]
            for j in range(K):
                s,l,mid=step(net,fine,s,D['a'][w,k+j],D['before'][w,k+j],xi[w]); i=(k+j)*SUBS
                for q,m in enumerate(mid):
                    e=i+(q+1)*sub; loss=loss+(net.error(m,unflat(D['st'][w,e]))*D['ok'][w,e]).mean()/len(mid)
                loss=loss+.1*(F.binary_cross_entropy_with_logits(l,D['touch'][w][torch.arange(len(w),device=dev)[:,None],i[:,None]+torch.arange(SUBS,device=dev)].any(1).float(),reduction='none').mean(-1)*D['ok'][w,i+SUBS]).mean(); states.append(s)
            return loss,states
        loss,_=go(*batch(sets,n,K))
        if paired is not None:
            A,Bb,k0=paired[int(rng.integers(len(paired)))]; w=torch.randint(W,(n//2,),device=dev); k=k0[w]
            la,sa=go(A,w,k); lb,sb=go(Bb,w,k); e=(k+K)*SUBS; real=net.difference(unflat(A['st'][w,e]),unflat(Bb['st'][w,e])); got=net.difference(sa[-1],sb[-1]); u=torch.maximum(net.floor,net.move_norm.std())*2
            good=A['ok'][w,e]*Bb['ok'][w,e]; loss=loss+.5*(la+lb)+.5*(F.smooth_l1_loss(got/u,real/u,reduction='none')*net.weight).mean(-1).mul(good).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step(); it+=1
    return net,it
turn=lambda A,B: torch.rad2deg(log(mm(A.transpose(-1,-2),B)).norm(dim=-1))
@torch.no_grad()
def judge(name,net,fine,it):
    row={'model':name,'updates':it}
    for lab,(lo,hi) in {'riding':(0,14),'scoop and pop':(16,28),'air':(28,44)}.items():
        P,Rr,V=[],[],[]
        for D in test:
            for k in range(lo,hi-8,3):
                s=unflat(D['st'][:,k*SUBS])
                for j in range(8): s,_,_=step(net,fine,s,D['a'][:,k+j],D['before'][:,k+j],xi)
                e=(k+8)*SUBS; tr=unflat(D['st'][:,e]); g=D['ok'][:,e]>0; P.append((s.bp-tr.bp).norm(dim=-1)[g]*1000); Rr.append(turn(s.bR,tr.bR)[g])
        row[lab]={'board mm':round(float(torch.cat(P).median()),1),'board deg':round(float(torch.cat(Rr).median()),1),'deg p90':round(float(torch.cat(Rr).quantile(.9)),1)}
    X,Y=[],[]
    for A,Bb,k0 in branch:
        i=torch.arange(W,device=dev); out=[]
        for D in (A,Bb):
            s=unflat(D['st'][i,k0*SUBS])
            for j in range(8): s,_,_=step(net,fine,s,D['a'][i,k0+j],D['before'][i,k0+j],xi)
            out.append(s)
        e=(k0+8)*SUBS; ra,rb=unflat(A['st'][i,e]),unflat(Bb['st'][i,e]); g=(A['ok'][i,e]*Bb['ok'][i,e])>0
        f=lambda a,b: torch.cat(((b.bp-a.bp)[:,2:],log(mm(a.bR.transpose(-1,-2),b.bR)),tv(a.bR,b.bw)-tv(a.bR,a.bw),(b.bv-a.bv)),-1)
        X.append(f(ra,rb)[g]); Y.append(f(out[0],out[1])[g])
    X,Y=torch.cat(X),torch.cat(Y); names=['height','roll angle','pitch angle','yaw angle','flip speed','pitch speed','spin speed','vx','vy','vz']; resp={}
    for i,nm in enumerate(names):
        a,b=X[:,i],Y[:,i]; fine_=torch.isfinite(a)&torch.isfinite(b); a,b=a[fine_],b[fine_]; big=a.abs()>a.abs().median(); lim=a.abs().quantile(.98); a,b=a.clamp(-lim,lim),b.clamp(-lim,lim); resp[nm]=[round(float(torch.corrcoef(torch.stack((a,b)))[0,1]),2),round(float((a[big].sign()==b[big].sign()).float().mean()),2)]
    row['effect of a leg change (correlation, right direction)']=resp; say(json.dumps(row)); return row
rows=[]; old=torch.load('runs/m4/plant_b/last.pt',map_location=dev,weights_only=False)['parts']['wm']; net=nets.World(task.feature_dim,xi.shape[-1],(1024,1024,1024)).to(dev); net.load_state_dict(old)
rows.append(judge('ollie model, untouched',net,False,0))
for name,kw in {'near-identical scoops':dict(sets=narrow),'varied scoops':dict(sets=wide),'varied + board counts 5x':dict(sets=wide,board=5.),'varied + pairs':dict(sets=wide,paired=train_branch),'varied, 5 ms steps':dict(sets=wide,fine=True,n=512),'varied, 5 ms steps + pairs':dict(sets=wide,fine=True,paired=train_branch,n=512)}.items():
    net,it=fit(**kw); rows.append(judge(name,net,kw.get('fine',False),it)); torch.save(net.state_dict(),f'{OUT}_{len(rows)}.pt'); json.dump(rows,open(f'{OUT}.json','w'),indent=1)
