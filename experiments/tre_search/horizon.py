"""Hundreds of clones out to the horizon, each a separate simulated tre flip attempt drawn in one scene. They cannot touch.
usage: python horizon.py STAGE [still]"""
from multiprocessing import Pool
import sys, os
os.chdir(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))); sys.path.insert(0,'experiments/tre_search'); STAGE=int(sys.argv[1]); STILL=len(sys.argv)>2
sys.argv=['x','0','0','0','experiments/tre_search/best_9.npz']
import numpy as np, mujoco as mj, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
import scoop as S; joints=S.targets; import feet as F
STEPS=84; AZ,EL,DIST=np.radians(122),np.radians(-20.5),8.6; LOOK=np.array([0.,0.,.35]); FAR=56.
fw=np.array([np.cos(EL)*np.cos(AZ),np.cos(EL)*np.sin(AZ),np.sin(EL)]); eye=LOOK-DIST*fw; side=np.array([np.sin(AZ),-np.cos(AZ)])
off=[]                                                                                                           # A regular grid, kept only where the camera can see it.
for i in range(-60,61):
    for j in range(-60,61):
        p=np.array([i*1.75+.4,j*1.95]); v=p-eye[:2]; z=v@fw[:2]/np.linalg.norm(fw[:2]); a=v@side
        if 2.4<z<FAR and abs(a)<.80*z+1.6: off.append((z,*p))
off=np.array(sorted(off))[:,1:]; N=len(off); m=S.m
def simulate(U):
    d=mj.MjData(m); d.qpos[:]=S.poses[S.first]; d.qpos[:7]=S.r['support_pose'][S.first]; mj.mj_differentiatePos(m,d.qvel,2/50,S.poses[S.first-1],S.poses[S.first+1]); d.qvel[:6]=0; d.joint('deck').qvel[0]=S.r['speed']
    for w in S.WHEELS: d.joint(w).qvel[0]=S.r['speed']/m.geom(w).size[0]
    Q,rot=[d.qpos.copy()],[]; on=[]; spin=flip=head=0.
    for k in range(STEPS):
        d.ctrl[:]=U[min(k,len(U)-1)]
        for _ in range(4):
            mj.mj_step(m,d,nstep=8); R=d.xmat[S.bd].reshape(3,3); h=np.arctan2(R[1,0],R[0,0]); spin+=(h-head+np.pi)%(2*np.pi)-np.pi; head=h; flip+=d.qvel[3]*8/1600
        feet=[False,False]; robot_down=False
        for a,b in d.contact.geom:
            for i in (0,1): feet[i]|=(a in S.shoe[i] and S.board[b]) or (b in S.shoe[i] and S.board[a])
            robot_down|=(a==S.ground and S.robot[b]) or (b==S.ground and S.robot[a])
        on.append((feet[0] and feet[1] and d.xmat[S.bd][8]>.9,robot_down))
        Q.append(d.qpos.copy()); rot.append((np.degrees(spin),np.degrees(flip)))
    on=np.array(on); full=abs(spin_flip(rot)[0]+360)<60 and abs(spin_flip(rot)[1]+360)<60
    return np.array(Q),np.array(rot),bool(full and on[-10:,0].mean()>.8 and not on[:,1].any())     # Landed: full turns, both feet on at the end, nothing touched the ground.
spin_flip=lambda rot: rot[42]                                                                       # Turns 0.56 s after the planned pop.
rng=np.random.default_rng(STAGE); smooth=lambda: (S.Ln@rng.normal(size=(S.K,len(S.act)))).ravel()
tries=lambda f,a: joints(np.load('runs/m5/search/'+f)['x'][a].astype(float))
def plans(rnd):
    if STAGE==0: return [joints(.05*smooth()) for _ in range(N)]
    if STAGE==1: X=np.load('runs/m5/search/tries_4.npz')['x']; X=np.vstack([X,np.load('runs/m5/search/tries_5.npz')['x'][:700]]); return [joints(x.astype(float)) for x in X[:N]]
    if STAGE==2: X=np.load('runs/m5/search/tries_5.npz')['x']; return [joints(x.astype(float)) for x in X[-(rnd+1)*N:][:N]]
    x=np.load('runs/m5/search/feet_3.npz')['x']; return [F.shaken(x,rng) for _ in range(N)]
TITLE=["CJ's motion copied onto the robot, before any search",'15:38   The search starts guessing','15:48   After about 60,000 more attempts','Latest   Moving the feet along the real skaters\' path'][STAGE]
W,H=1920,1080; m.vis.global_.offwidth,m.vis.global_.offheight=W,H; m.vis.quality.shadowsize=8192; m.vis.map.znear=.02; m.vis.map.shadowclip=9
big,mid=ImageFont.load_default(size=44),ImageFont.load_default(size=32)
opt=mj.MjvOption(); pert=mj.MjvPerturb(); cam=mj.MjvCamera(); cam.elevation,cam.azimuth,cam.distance=np.degrees(EL),np.degrees(AZ),DIST; m.vis.map.fogstart=14/m.stat.extent; m.vis.map.fogend=58/m.stat.extent; m.vis.rgba.fog[:]=[.20,.27,.37,1]; m.vis.rgba.haze[:]=[.20,.27,.37,1]; m.vis.map.zfar=80/m.stat.extent; m.vis.map.shadowclip=34/m.stat.extent
D=[mj.MjData(m) for _ in range(N)]; root=S.root
def draw(r,Q,t,lines):
    for i,d in enumerate(D):
        a=min(int(t),STEPS-1); q=Q[i][a].copy(); s=np.zeros(m.nv); mj.mj_differentiatePos(m,s,1,Q[i][a],Q[i][a+1]); mj.mj_integratePos(m,q,s,t-a)
        q[:2]+=off[i]; q[root:root+2]+=off[i]; d.qpos[:]=q
        mj.mj_forward(m,d) if i==0 else mj.mj_kinematics(m,d)
    cam.lookat[:]=LOOK+[1.2*t/50,0,0]; r.update_scene(D[0],camera=cam); r.scene.flags[mj.mjtRndFlag.mjRND_FOG]=1
    for d in D[1:]: mj.mjv_addGeoms(m,d,opt,pert,mj.mjtCatBit.mjCAT_DYNAMIC,r.scene)
    im=Image.fromarray(r.render()); g=ImageDraw.Draw(im,'RGBA'); g.rectangle((0,H-172,W,H),fill=(10,18,30,190))
    for (x,y),text,color,font in lines: g.text((x,y),text,color,font)
    return im
if __name__=='__main__':
  pool=Pool(6)
  with mj.Renderer(m,H,W,max_geom=120000) as r:
      out=None if STILL else imageio_ffmpeg.write_frames(f'runs/m5/search/clips/horizon_{STAGE}.mp4',(W,H),fps=30,quality=8,macro_block_size=8)
      if out: next(out)
      for rnd in range(1):
          Q,rot,ok=zip(*pool.map(simulate,plans(rnd),chunksize=8)); E=np.array([x[42] for x in rot])                          # Turns 0.56 s after the planned pop.
          spun,flipped=int((abs(E[:,0]+360)<60).sum()),int((abs(E[:,1]+360)<60).sum())
          landed=sum(ok); print('stage',STAGE,'round',rnd,'spin',spun,'flip',flipped,'landed',landed,flush=True)
          for t in ([22.,28.,36.] if STILL else np.arange(0,STEPS-1,50/60)):
              L=[((40,H-156),TITLE,'#f2f6fa',big),((40 if t<=42 else 1240,H-68),f'{N} separate attempts, half speed','#a7b9ce',mid)]
              if t>42: L+=[((40,H-68),f'Full spin: {spun} of {N}','#5fe0c0',mid),((440,H-68),f'Full flip: {flipped} of {N}','#5fe0c0',mid),((840,H-68),f'Landed: {landed} of {N}','#ff7a6b',mid)]
              im=draw(r,Q,t,L)
              if STILL: im.resize((960,540)).save(f'runs/m5/search/clips/still_{STAGE}_{int(t)}.png')
              else: out.send(im.tobytes())
          if STILL: print('geoms drawn',r.scene.ngeom)
      if out: out.close()
