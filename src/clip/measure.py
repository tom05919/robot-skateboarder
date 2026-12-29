"""Board and feet in the deck's own frame, in metres and real seconds, for clips 5 and 3."""
import numpy as np
AX=.44
def measure(d, front_is_left, good, rolling, dead=()):
    z=np.load(d+"/features.npz"); q=np.load(d+"/wheels.npz"); tau=np.load(d+"/clock.npz")["tau"]; t=z["t"]; W=q["wheels"]; feet=z["feet"][...,:2]*2; body=z["kp"][...,:2]*2
    use=np.array([i for i in good if i not in dead]); mid=W.mean(1); v=W[:,1]-W[:,0]; L=np.linalg.norm(v,axis=1); roll=np.array([i for i in rolling if i not in dead])
    g=[np.polyfit(W[roll,k,0],W[roll,k,1],1) for k in(0,1)]; tilt=np.degrees(np.arctan2(-v[:,1],v[:,0])); base=np.polyfit(mid[roll,0],tilt[roll],1)
    s=np.interp(np.arange(len(t)),roll,np.convolve(np.pad(L[roll],2,"edge"),np.ones(5)/5,"valid"))/AX
    ex=v/L[:,None]; ez=np.stack([ex[:,1],-ex[:,0]],1)
    dk=lambda p: np.stack([((p-mid)*ex).sum(1),((p-mid)*ez).sum(1)],1)/s[:,None]
    up=lambda p: np.stack([(p[:,0]-mid[:,0]),-(p[:,1]-(np.polyval(g[0],p[:,0])+np.polyval(g[1],p[:,0]))/2)],1)/s[:,None]   # world: x from board middle, height above axle line when rolling
    A,B=((17,19,0),(20,22,1)) if front_is_left else ((20,22,1),(17,19,0)); hipL,hipR=11,12; ankF,ankR=(15,16) if front_is_left else (16,15)
    o=dict(tau=tau,t=t,pitch=tilt-np.polyval(base,mid[:,0]),rear=(np.polyval(g[0],W[:,0,0])-W[:,0,1])/s,front=(np.polyval(g[1],W[:,1,0])-W[:,1,1])/s)
    for n,(toe,heel,an) in(("F",A),("R",B)): o[n+"toe"],o[n+"heel"],o[n+"ank"]=dk(feet[:,toe-15]),dk(feet[:,heel-15]),dk(feet[:,an])
    o["hip"]=up(body[:,[11,12]].mean(1)); o["ankF"]=up(body[:,ankF]); o["ankR"]=up(body[:,ankR]); o["sho"]=up(body[:,[5,6]].mean(1))
    return {k:v[use] for k,v in o.items()}
clip5=lambda: measure("d5",True,range(17,202),[*range(17,80),196,197,198,201],dead=(200,))
clip3=lambda: measure("d3",False,range(0,104),range(60,103))
if __name__=="__main__":
    for n,c,t0 in(("clip 5",clip5(),.395),("clip 3",clip3(),0.)):
        print(n,"time from pop | tilt rear front cm | front toe x z heel x z | rear toe x z heel x z | hip x, height | ankles F R height")
        for a in np.arange(-.40,.90,.04):
            i=np.abs(c["tau"]-t0-a).argmin()
            if abs(c["tau"][i]-t0-a)<.02: print(f"{a:6.2f} | {c['pitch'][i]:5.1f} {100*c['rear'][i]:5.1f} {100*c['front'][i]:5.1f} | "+" | ".join(" ".join(f"{100*x:4.0f}" for x in(*c[f+'toe'][i],*c[f+'heel'][i])) for f in "FR")+f" | {100*c['hip'][i,0]:4.0f} {100*c['hip'][i,1]:4.0f} | {100*c['ankF'][i,1]:4.0f} {100*c['ankR'][i,1]:4.0f}")
