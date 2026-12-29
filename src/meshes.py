"""Make original, metric MuJoCo meshes for the deck, tire and hardware."""
from math import sin, cos, pi, tan, radians
from pathlib import Path
import numpy as np
OUT=Path("assets/meshes")
# Top to bottom JPEG coordinates. The outer drill holes and inner holes anchor
# the image, with a little bleed around the edge so no backdrop winds up on a rail.
nose,tail=370.434,366.166
half=92.075
def px(x):return np.interp(x,[-tail,-212.725,-158.75,158.75,212.725,nose],[1216,997,918,374,295,48])
def uv(x,y):
    v=px(x)
    cx=np.interp(v,[48,295,500,700,997,1216],[527,528,529,530,531,531])
    return ((cx+y*1.646)/1060,1-v/1260)
# (remaining mm along length, half-width mm)
end=[(0,0),(1,14),(3.4,27),(7.5,40),(13.5,52),(21.5,64),(31.5,74.5),(43.5,83),(57,89.7),(72,95),(89,99),(109,101.6),(130,103.4),(151,104.5)]
end=[(x*.88,w*.878) for x,w in end]
stations=[(-tail+x,w) for x,w in end]+[(-226,half),(-212.725,half),(-186,half),(-158.75,half),(-110,half),(0,half),(110,half),(158.75,half),(186,half),(212.725,half),(226,half)]+[(nose-x,w) for x,w in reversed(end)]
def height(x,y):
    # Quadratic transition over 40 mm, then a straight kick.
    k=max(0,abs(x)-218)
    lift=(k*k/80 if k<40 else k-20)*tan(radians(19 if x>0 else 17))
    return lift+7.5*(max(0,abs(y)-26)/(half-26))**2*min(1,max(0,(332-abs(x))/110))
def write(name,vertices,faces,texcoords=None):
    with (OUT/f"{name}.obj").open("w") as f:
        print("# Robot Skateboarder / "+name+" / metres",file=f)
        for x,y,z in vertices: print(f"v {x*.001:.8f} {y*.001:.8f} {z*.001:.8f}",file=f)
        if texcoords is not None:
            for u,v in texcoords:print(f"vt {u:.7f} {v:.7f}",file=f)
        for face in faces:
            print("f",*(f"{i+1}/{i+1}" if texcoords is not None else str(i+1) for i in face),file=f)
def strip(a,b):
    return [(a[k],b[k],b[k+1]) for k in range(len(a)-1)]+[(a[k],b[k+1],a[k+1]) for k in range(len(a)-1)]
# Sweep a tapered grid of cross sections. The middle and corners are flat across the bolts.
p=[]; faces=[]; side1=[]; side2=[]
for x,w in stations:
    ys=[0] if not w else np.array([-1,-.875,-.75,-.625,-.50,-.375,-.25,0,.25,.375,.50,.625,.75,.875,1])*w
    ids=list(range(len(p),len(p)+len(ys)))
    p.extend((x,y,height(x,y)) for y in ys)
    side1.append(ids[0]);side2.append(ids[-1])
    if len(side1)==2:
        faces.extend([(0,i,i+1) for i in ids[:-1]])
    elif len(ids)==1 and len(side1)>2:
        faces.extend([(i,ids[0],i+1) for i in prev[:-1]])
    elif len(side1)>2: faces+=strip(prev,ids)
    prev=ids
write('april',[(x,y,z-5) for x,y,z in p],[f[::-1] for f in faces],[uv(x,y) for x,y,z in p])
write('grip',[(x,y,z+5.3) for x,y,z in p],faces)
edge=side1+side2[-2:0:-1]
def rim(name,z1,z2):
    v=[]; f=[]
    for idx in edge:
        x,y,z=p[idx]
        v.extend([(x,y,z+z1),(x,y,z+z2)])
    for i in range(0,len(v),2):f+=strip([i,i+1],[(i+2)%len(v),(i+2)%len(v)+1])
    write(name,v,f)
rim("maple",-4.8,4.4)
rim("ply",-5.08,-4.8)
rim("edge",4.4,5.3)
# Flat-sided convex kick contacts. The local origin is the hinge seam.
for name,L,ang in [('tail',tail,17),('nose',nose,19)]:
    ring=[(0,-half), (0,half)]+[((L-d-238)/cos(radians(ang)), w) for d,w in reversed(end) if d<L-238]+[((L-d-238)/cos(radians(ang)),-w) for d,w in end[1:] if d<L-238]
    # clockwise from above
    n=len(ring)
    f=[(0,i,i+1) for i in range(1,n-1)]+[(n,i+1+n,i+n) for i in range(1,n-1)]
    for i in range(n):f+=strip([i+n,i],[(i+1)%n+n,(i+1)%n])
    write(name,[(x,y,z) for z in [-5,5] for x,y in ring],f)
# Circular profiles around local Y. The tread is 14.5 mm wide and the sidewalls step into a bearing well.
def turn(name,profile,n=48):
    vertices=[];faces=[]
    for i in range(n):
        for r,y in profile:vertices.append((r*cos(2*pi*i/n),y,r*sin(2*pi*i/n)))
    for i in range(n):
        for j in range(len(profile)):
            def v(i,j):return (i%n)*len(profile)+j%len(profile)
            faces.extend([(v(i,j),v(i,j+1),v(i+1,j+1)),(v(i,j),v(i+1,j+1),v(i+1,j))])
    write(name,vertices,faces)
profile=[(25,7.25),(24.85,9.2),(24.2,11.3),(22.6,13.55),(20.5,14.65),(18.5,15),(14,15),(12.4,14.5),(11.3,13.5),(11,12)]
turn("classic",profile+[(r,-y) for r,y in profile[::-1]])
turn("nut",[(7,2.9),(6,3.65),(3.5,3.65),(3.5,-3.65),(6,-3.65),(7,-2.9)],6)
