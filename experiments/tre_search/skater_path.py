"""Board path measured by eye from two slow-motion tre flips, a free-flight fit, and the robot's best scoops. Yaw is the clock."""
import sys; sys.path[:0]=['.','experiments/tre_search']; sys.argv=['x']
import numpy as np, mujoco as mj, scoop as S
from PIL import Image, ImageDraw, ImageFont
D=np.degrees; I=np.array([.0055,.06661,.06871])
TOE=np.array([[-3,23],[-20,40],[-45,41],[-85,41],[-92,41],[-104,40],[-112,39],[-175,5],[-185,-6],[-190,-10],[-198,-13],[-205,-16],[-228,-27],[-256,-35],[-263,-36],[-272,-36],[-282,-34]]); HEEL=np.array([[-22,33],[-35,38],[-51,40],[-61,40],[-110,36],[-143,24],[-180,3],[-182,0],[-184,-2],[-188,-4],[-219,-16],[-283,-29],[-360,-2]])
ROLL=np.array([[-3,-5],[-60,-5],[-85,-8],[-92,-10],[-104,-20],[-112,-20],[-175,-88],[-185,-97],[-180,-90],[-270,-270],[-360,-360]])
def euler(y,p,r):
    y,p,r=np.radians([y,p,r]); c,s=np.cos,np.sin
    return np.array([[c(y),-s(y),0],[s(y),c(y),0],[0,0,1]])@np.array([[c(p),0,-s(p)],[0,1,0],[s(p),0,c(p)]])@np.array([[1,0,0],[0,c(r),-s(r)],[0,s(r),c(r)]])
def ex(v):
    a=np.linalg.norm(v)+1e-12; k=v/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def ang(R): return np.array([np.arctan2(R[1,0],R[0,0]),np.arcsin(np.clip(R[2,0],-1,1)),np.arctan2(R[2,1],R[2,2])])
def fly(R,w,T,n=240):
    L=R@(I*w); out=[ang(R)]; Rs=[R]; dt=T/n
    for _ in range(n):
        w1=R.T@L/I; Rm=R@ex(w1*dt/2); R=R@ex((Rm.T@L/I)*dt); out.append(ang(R)); Rs.append(R)
    o=np.unwrap(np.array(out),axis=0); return D(o),Rs
def fit():
    from mujoco import minimize
    def res(X):
        out=[]
        for x in X.T:
            o,_=fly(euler(x[3],x[4],x[5]),x[:3]*10,.40); yaw=o[:,0]
            if yaw[-1]>-330 or not np.all(np.isfinite(o)): out.append(np.full(40,3.)); continue
            f=lambda k,q: np.interp(-q,-yaw,o[:,k]); P=np.vstack([TOE[3:],HEEL[4:]]); out.append(np.r_[(f(1,P[:,0])-P[:,1])/10,(f(2,ROLL[2:,0])-ROLL[2:,1])/20][:40]) if len(P)+len(ROLL)-2>=40 else out.append(np.r_[(f(1,P[:,0])-P[:,1])/10,(f(2,ROLL[2:,0])-ROLL[2:,1])/20,np.zeros(40-len(P)-len(ROLL)+2)])
        return np.stack(out,1)
    best=None; rng=np.random.default_rng(0)
    for _ in range(14):
        x0=np.r_[rng.uniform(-2.6,-1.2),rng.uniform(-.3,1.2),rng.uniform(-1.8,-.8),-70,40,-8]; x,_=minimize.least_squares(x0,res,verbose=0,max_iter=40); c=(res(x[:,None])**2).mean()
        if best is None or c<best[0]: best=(c,x)
    return best
if __name__=='__main__':
    c,x=fit(); o,Rs=fly(euler(x[3],x[4],x[5]),x[:3]*10,.42); print('fit error (units of 10 deg)',round(c**.5,2),'spin rad/s',np.round(x[:3]*10,1),'start yaw, nose, roll',np.round(x[3:]),'L',np.round(euler(*x[3:])@(I*x[:3]*10),2)); k=np.argmin(abs(o[:,0]+360)); print('time from yaw -90 to -360 at this spin',round((k-np.argmin(abs(o[:,0]+90)))*.42/240,3),'s; roll there',round(o[k,2]),'nose',round(o[k,1]))
    for y in (-90,-120,-150,-180,-225,-270,-315,-360): i=np.argmin(abs(o[:,0]-y)); print(f'  yaw {y}: nose {o[i,1]:.0f} roll {o[i,2]:.0f}')
    np.savez('runs/m5/views/path.npz',yaw=o[:k+1,0],nose=o[:k+1,1],roll=o[:k+1,2],w=x[:3]*10,start=x[3:],toe=TOE,heel=HEEL,rolls=ROLL)
    robot={}
    for n in ('best_6','scoop_8'):
        _,(Q,_)=S.roll(np.load(f'experiments/tre_search/{n}.npz')['x'],True); R=[]
        for q in Q: M=np.zeros(9); mj.mju_quat2Mat(M,q[3:7]); R.append(ang(M.reshape(3,3)))
        a=D(np.unwrap(np.array(R),axis=0)); robot[n]=a[:np.argmin(a[:,0])+1]
    W,H=1500,520; im=Image.new('RGB',(W,H),'#101c2c'); d=ImageDraw.Draw(im); f=ImageFont.load_default(size=17); big=ImageFont.load_default(size=22)
    for j,(title,lo,hi,col) in enumerate((('How high the nose points',-60,80,1),('How far the board has flipped',-450,60,2))):
        X=lambda y: 90+j*740-y/380*600; Y=lambda v: 470-(v-lo)/(hi-lo)*390; d.text((90+j*740,14),title+' (degrees)','#f2f6fa',big)
        for y in range(0,-361,-90): d.line((X(y),80,X(y),470),fill='#2a3a50'); d.text((X(y)-14,476),str(-y),'#a7b9ce',f)
        for v in (range(-40,81,40) if j==0 else range(-360,1,90)): d.line((90+j*740,Y(v),690+j*740,Y(v)),fill='#2a3a50'); d.text((42+j*740,Y(v)-10),str(v),'#a7b9ce',f)
        for n,c2 in (('best_6','#ff7a6b'),('scoop_8','#ffb468')): d.line([(X(a[0]),Y(np.clip(a[col],lo,hi))) for a in robot[n]],fill=c2,width=3)
        d.line([(X(a[0]),Y(a[col])) for a in o[:k+1]],fill='#5fe0c0',width=4)
        for P,c2 in ((TOE,'#ffffff'),(HEEL,'#6db7ff')) if j==0 else ((ROLL,'#ffffff'),):
            for y,v in P: d.ellipse((X(y)-5,Y(v)-5,X(y)+5,Y(v)+5),fill=c2)
        d.text((250+j*740,496),'spin so far (degrees)','#a7b9ce',f)
    for i,(t,c2) in enumerate((('skater, toe side','#ffffff'),('skater, heel side','#6db7ff'),('physics fit','#5fe0c0'),('robot, lucky one','#ff7a6b'),('robot, latest','#ffb468'))): d.text((90+i*180,48),t,c2,f)
    im.save('runs/m5/views/path.png')
