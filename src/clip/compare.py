"""Both real ollies above, the G1 reference below, lined up at the pop. Quarter speed."""
import subprocess, sys, numpy as np, mujoco as mj, imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from src.g1 import build
R="runs/m3/"; SRC,OUT,LABEL=(sys.argv[1:]+["assets/ollie.npz",R+"ref/human-vs-g1.mp4","G1 reference, played back without physics"][len(sys.argv)-1:])[:3]; r=np.load(SRC); m=build(); d=mj.MjData(m); m.vis.global_.offwidth,m.vis.global_.offheight=1280,720
root=m.jnt_qposadr[m.body("g1_pelvis").jntadr[0]]; adr=m.jnt_qposadr[[m.actuator(i).trnid[0] for i in range(m.nu)]]; T=np.arange(len(r["root_pos"]))/50; pop,land=float(r["t_pop"]),float(r["t_land"]); f1,f2=ImageFont.load_default(size=22),ImageFont.load_default(size=30)
def clip(c,t0,box):
    z=np.load(f"{R}d{c}/features.npz"); tau=np.load(f"{R}d{c}/clock.npz")["tau"]-t0; path=f"{R}clips/ollie_data{c}.mov"
    w,h=map(int,subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","stream=width,height","-of","csv=p=0:s=x",path],capture_output=True,text=True).stdout.strip().split("x")); W,H=w//4*2,h//4*2
    pts=np.array([float(x.strip(",")) for x in subprocess.run(["ffprobe","-v","error","-select_streams","v:0","-show_entries","frame=pts_time","-of","csv=p=0",path],capture_output=True,text=True).stdout.split()])
    raw=subprocess.run(["ffmpeg","-v","error","-i",path,"-fps_mode","passthrough","-vf",f"scale={W}:{H}","-frames:v",str(int((pts<=z["t"][-1]+.001).sum())),"-f","rawvideo","-pix_fmt","rgb24","-"],capture_output=True).stdout
    F=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3)[[np.abs(pts-a).argmin() for a in z["t"]]]; wh=np.load(f"{R}d{c}/wheels.npz")["wheels"].mean(1)/2; cx=np.convolve(np.pad(wh[:,0],6,"edge"),np.ones(13)/13,"valid"); base=np.percentile(wh[:,1],90)
    def at(s):
        i=np.abs(tau-s).argmin(); s0=box; x0=int(np.clip(cx[i]-s0*.62,0,W-s0*1.24)); y0=int(np.clip(base-s0*.86,0,H-s0)); return Image.fromarray(F[i][y0:y0+s0,x0:x0+int(s0*1.24)]).resize((620,500)),tau[0]<=s<=tau[-1]
    return at
a,b=clip(5,.395,480),clip(3,0.,500); cam=mj.MjvCamera(); cam.distance,cam.elevation,cam.azimuth=2.5,-7,90
v=imageio_ffmpeg.write_frames(OUT,(1280,1120),fps=50,quality=8); next(v)
with mj.Renderer(m,height=540,width=1280) as ren:
    for t in np.arange(pop-.42,pop+.95,.005):
        k=t*50; i=int(k); w=k-i; j=min(i+1,len(T)-1); L=lambda n:(1-w)*r[n][i]+w*r[n][j]
        def Q(n): q=(1-w)*r[n][i]+w*r[n][j]*np.sign(r[n][i]@r[n][j]); return q/np.linalg.norm(q)
        d.qpos[:]=m.qpos0; d.qpos[:3],d.qpos[3:7]=L("board_pos"),Q("board_quat"); d.qpos[root:root+3],d.qpos[root+3:root+7],d.qpos[adr]=L("root_pos"),Q("root_quat"),L("joint_pos"); mj.mj_forward(m,d)
        cam.lookat[:]=[d.qpos[0],0,.62]; ren.update_scene(d,camera=cam); fr=Image.new("RGB",(1280,1120),"#101c2c"); fr.paste(Image.fromarray(ren.render()),(0,580)); D=ImageDraw.Draw(fr)
        s=t-pop if t<pop else (t-pop)/float(r["air"])*.45 if t<land else .45+t-land
        for x,(at,name) in zip((10,650),((a,"Clip 5 (crouch and pop)"),(b,"Clip 3 (catch and landing)"))):
            im,live=at(s); im=im if live else Image.blend(im,Image.new("RGB",im.size),.65); fr.paste(im,(x,50)); D.text((x+4,24),name+("" if live else "  (outside clip)"),"#f2f6fa",f1,anchor="lm")
        D.text((16,600),LABEL,"#f2f6fa",f1,anchor="lm"); D.text((1264,600),f"{t-pop:+.2f} s from pop","#ffb468",f2,anchor="rm"); v.send(fr.tobytes())
v.close(); print("saved")
