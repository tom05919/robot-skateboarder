"""Re-anchor stretches where the tracker slipped, using a few hand-read marks as guides, then refine on the picture."""
import subprocess, sys, json, numpy as np, cv2
clip,feat,wh,marks=sys.argv[1],sys.argv[2],sys.argv[3],{int(k):np.array(v,float) for k,v in json.loads(sys.argv[4]).items()}
lo,hi,tplframe=int(sys.argv[5]),int(sys.argv[6]),int(sys.argv[7])
z=np.load(feat); t=z["t"]; ank=z["kp"][:,15:17,:2].mean(1)*2; q=np.load(wh); W=q["wheels"].copy(); C=q["score"].copy()
w,h=map(int,subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=p=0:s=x",clip],capture_output=True,text=True).stdout.strip().split("x"))
def frame(i): return np.frombuffer(subprocess.run(["ffmpeg","-v","error","-ss",str(max(0,t[i]-.002)),"-i",clip,"-frames:v","1","-f","rawvideo","-pix_fmt","gray","-"],capture_output=True).stdout,np.uint8).reshape(h,w).astype(np.float32)
R=15; T=[cv2.getRectSubPix(frame(tplframe),(2*R+1,)*2,tuple(map(float,W[tplframe,k]))) for k in(0,1)]
keys=sorted(marks); off=np.array([marks[k]-ank[k] for k in keys]); S=[]
for i in range(lo,hi+1):
    f=frame(i); g=ank[i]+np.stack([[np.interp(i,keys,off[:,k,a]) for a in(0,1)] for k in(0,1)]); s=9 if i in marks else 22; cand=[]
    for k in(0,1):
        a=cv2.matchTemplate(cv2.getRectSubPix(f,(2*(R+s)+1,)*2,tuple(map(float,g[k]))),T[k],cv2.TM_CCOEFF_NORMED); yy,xx=np.unravel_index(np.argsort(a.ravel())[::-1][:80],a.shape)
        cand.append([(a[y,x]-.004*np.hypot(x-s,y-s),g[k]+[x-s,y-s],a[y,x]) for y,x in zip(yy,xx)])
    L=187; best=max(((ca[0]+cb[0]-.02*max(0,abs(np.linalg.norm(cb[1]-ca[1])-L)-6),ca,cb) for ca in cand[0] for cb in cand[1]),key=lambda r:r[0])
    W[i]=[best[1][1],best[2][1]]; C[i]=[best[1][2],best[2][2]]
    c=np.array([np.clip(W[i].mean(0)[0],200,w-200),np.clip(W[i].mean(0)[1]-50,150,h-150)]); k=cv2.cvtColor(cv2.getRectSubPix(f,(400,300),tuple(map(float,c))).astype(np.uint8),cv2.COLOR_GRAY2BGR)
    for j,col in((0,(0,0,255)),(1,(0,255,0))): cv2.circle(k,tuple(np.round(W[i,j]-c+[199.5,149.5]).astype(int)),14,col,1)
    v=W[i,1]-W[i,0]; cv2.putText(k,f"i{i} {t[i]:.3f}s tilt {np.degrees(np.arctan2(-v[1],v[0])):.0f} {C[i].min():.2f}",(6,20),0,.6,(0,255,255),2); S.append(k)
np.savez(wh,t=t,wheels=W,score=C); S+=[np.zeros_like(S[0])]*(-len(S)%6); cv2.imwrite(wh.replace(".npz","-fix.png"),np.vstack([np.hstack(S[r:r+6]) for r in range(0,len(S),6)]))
