"""Draw the recovered 3D body over the clip. Left: original. Right: with body."""
import subprocess, sys
sys.argv=["motion.py"]; import os; HERE = os.path.dirname(os.path.abspath(__file__)); __file__ = os.path.join(HERE, "motion.py"); exec(open(__file__).read().split("def load():")[0])
import cv2
from concurrent.futures import ProcessPoolExecutor
C=os.environ["CLIP"]; D=f"{ROOT}/d{C}/"; m=np.load(D+"motion.npz"); f0=np.load(D+"features.npz"); c=np.load(D+"clock.npz"); first=int(c["first"])
body=make_smplx("supermotion"); faces=body.faces.astype(int); K=m["K"]; W,H=map(int,m["size"]); t=f0["t"][first:]; tau=c["tau"][first:]
idx=np.array([np.abs(m["time"]-x).argmin() for x in tau])
with torch.no_grad():
    V=body(body_pose=torch.tensor(m["body_pose"][idx]).float(),betas=torch.tensor(m["betas"][idx]).float(),global_orient=torch.tensor(m["orient"][idx]).float(),transl=torch.tensor(m["transl"][idx]).float()).vertices.numpy()
all_t=np.array([float(x.strip(",")) for x in subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","frame=pts_time","-of","csv=p=0",f"{ROOT}/clips/ollie_data{C}.mov"],capture_output=True,text=True).stdout.split()])
raw=subprocess.run(["ffmpeg","-v","error","-i",f"{ROOT}/clips/ollie_data{C}.mov","-fps_mode","passthrough","-vf",f"scale={W}:{H}","-frames:v",str(int((all_t<=t[-1]+.001).sum())),"-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
F=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3)[[np.abs(all_t-x).argmin() for x in t]]
light=np.array([.3,-.6,-.74])
def draw(i):
    img=F[i].copy(); v=V[i]; p=(v@K.T); p=(p[:,:2]/p[:,2:]); tri=v[faces]
    n=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]); n/=np.linalg.norm(n,axis=1,keepdims=True)+1e-9
    vis=(n*tri.mean(1)).sum(1)<0; order=np.argsort(-tri[:,:,2].mean(1)); order=order[vis[order]]
    lay=img.copy(); shade=np.clip(.45+.55*np.abs(n@light),0,1)
    for q in order: cv2.fillConvexPoly(lay,np.round(p[faces[q]]*16).astype(np.int32),tuple(int(a) for a in np.array([90,190,255])*shade[q]),lineType=cv2.LINE_AA,shift=4)
    out=cv2.addWeighted(lay,.72,img,.28,0)
    pair=np.hstack([F[i],out])
    for x0,s in((0,"your clip"),(W,"recovered body")): cv2.putText(pair,s,(x0+16,34),cv2.FONT_HERSHEY_SIMPLEX,.9,(255,255,255),2,cv2.LINE_AA)
    cv2.putText(pair,f"real time {tau[i]:.2f} s",(W-250,34),cv2.FONT_HERSHEY_SIMPLEX,.8,(255,230,90),2,cv2.LINE_AA); return pair
P=[draw(i) for i in range(len(t))]
o=subprocess.Popen(["ffmpeg","-v","error","-y","-f","rawvideo","-pix_fmt","rgb24","-s",f"{2*W}x{H}","-r","25","-i","-","-pix_fmt","yuv420p","-crf","20",D+"overlay.mp4"],stdin=subprocess.PIPE)
for x in P: o.stdin.write(x.tobytes())
o.stdin.close(); o.wait()
pick=[int(len(P)*a) for a in(.12,.38,.5,.62,.8,.95)]
cv2.imwrite(D+"check.png",np.vstack([np.hstack([P[i][:,W:] for i in pick[r:r+2]]) for r in(0,2,4)])[::2,::2,::-1]); print("done",len(P))
