"""Track the two near wheels by template matching, both ways from one marked frame. Full resolution."""
import subprocess, sys, json, numpy as np, cv2
clip,feat,out,seed,marks=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4]),json.loads(sys.argv[5])
z=np.load(feat); t=z["t"]
w,h=map(int,subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=p=0:s=x",clip],capture_output=True,text=True).stdout.strip().split("x"))
pts=np.array([float(x.strip(",")) for x in subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","frame=pts_time","-of","csv=p=0",clip],capture_output=True,text=True).stdout.split()])
ids=[np.abs(pts-a).argmin() for a in t]; need=set(ids)
p=subprocess.Popen(["ffmpeg","-v","error","-i",clip,"-fps_mode","passthrough","-f","rawvideo","-pix_fmt","gray","-"],stdout=subprocess.PIPE); G={}
for k in range(max(ids)+1):
    b=p.stdout.read(w*h)
    if k in need: G[k]=np.frombuffer(b,np.uint8).reshape(h,w)
p.kill(); F=[G[i] for i in ids]
R=17
def patch(f,c): return cv2.getRectSubPix(f.astype(np.float32),(2*R+1,2*R+1),(float(c[0]),float(c[1])))
def match(f,tpl,c,s):
    a=cv2.getRectSubPix(f.astype(np.float32),(2*(R+s)+1,)*2,(float(c[0]),float(c[1]))); m=cv2.matchTemplate(a,tpl,cv2.TM_CCOEFF_NORMED); return m
def go(c0,c1,order):
    P={seed:np.array([c0,c1],float)}; Q={seed:np.ones(2)}; first=[patch(F[seed],c) for c in (c0,c1)]; vel=np.zeros((2,2)); prev=seed
    for i in order:
        dt=abs(t[i]-t[prev]); s=int(np.clip(12+900*max(0,dt-.0)*.35,14,60)); P[i]=np.zeros((2,2)); Q[i]=np.zeros(2)
        m=[]
        for k in(0,1):
            g=P[prev][k]+vel[k]; a=.5*match(F[i],patch(F[prev],P[prev][k]),g,s)+.5*match(F[i],first[k],g,s); m.append((a,g))
        # The two wheels keep a nearly fixed distance, so choose the pair that agrees on it.
        L=np.linalg.norm(P[prev][1]-P[prev][0]); best=(-9,None)
        cand=[]
        for a,g in m:
            q=np.argsort(a.ravel())[::-1][:60]; yy,xx=np.unravel_index(q,a.shape); cand.append([(a[y,x],g+[x-s,y-s],(y,x)) for y,x in zip(yy,xx)])
        for ca in cand[0]:
            for cb in cand[1]:
                v=ca[0]+cb[0]-.02*abs(np.linalg.norm(cb[1]-ca[1])-L)
                if v>best[0]: best=(v,ca,cb)
        for k in(0,1):
            a,g=m[k]; sc,c,(y,x)=best[1+k]
            if 0<y<a.shape[0]-1 and 0<x<a.shape[1]-1:   # Sub-pixel peak
                dx=(a[y,x+1]-a[y,x-1])/(2*(2*a[y,x]-a[y,x+1]-a[y,x-1])+1e-9); dy=(a[y+1,x]-a[y-1,x])/(2*(2*a[y,x]-a[y+1,x]-a[y-1,x])+1e-9); c=c+np.clip([dx,dy],-.5,.5)
            P[i][k]=c; Q[i][k]=sc
        step=(P[i]-P[prev]); vel=.6*vel+.4*step if dt<.05 else vel; prev=i
    return P,Q
n=len(F); a=go(*marks,range(seed+1,n)); b=go(*marks,range(seed-1,-1,-1)); P={**b[0],**a[0]}; Q={**b[1],**a[1]}
W=np.array([P[i] for i in range(n)]); C=np.array([Q[i] for i in range(n)]); np.savez(out,t=t,wheels=W,score=C)
d=np.linalg.norm(W[:,1]-W[:,0],axis=1); ang=np.degrees(np.arctan2(-(W[:,1,1]-W[:,0,1]),W[:,1,0]-W[:,0,0]))
for i in range(0,n,8): print(f"i{i} {t[i]:.3f}s rear {W[i,0].round(0)} front {W[i,1].round(0)} apart {d[i]:.0f} tilt {ang[i]:5.1f} score {C[i].round(2)}")
S=[]
for i in np.linspace(0,n-1,24).astype(int):
    c=W[i].mean(0); k=cv2.cvtColor(cv2.getRectSubPix(F[i],(400,300),(float(np.clip(c[0],200,w-200)),float(np.clip(c[1]-50,150,h-150)))),cv2.COLOR_GRAY2BGR); o=np.array([np.clip(c[0],200,w-200)-199.5,np.clip(c[1]-50,150,h-150)-149.5])
    for j,col in((0,(0,0,255)),(1,(0,255,0))): cv2.circle(k,tuple(np.round(W[i,j]-o).astype(int)),14,col,2)
    cv2.putText(k,f"i{i} {t[i]:.2f}s",(6,20),0,.6,(0,255,255),2); S.append(k)
cv2.imwrite(out.replace(".npz",".png"),np.vstack([np.hstack(S[r:r+6]) for r in range(0,24,6)]))
