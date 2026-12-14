"""Four simultaneous views of exact returned NPY motion. Y-up in world metres."""
import math
import os
from pathlib import Path
import subprocess

import cv2
import numpy as np
from scipy.spatial import ConvexHull

from round1.codec import PARENTS, check, decode201, forward_kinematics, sha256
from round3.report import pose
from round4.videos import PAIRS, WIDTH, HEIGHT, text, line, check_video
from round6.plane import SOURCE
from .sole import template

WHITE = (255,255,255)
INK = (53,42,23)
FAINT = (113,98,80)
BG = (246,247,245)
AQUA = (106,113,7)
WARN = (53,64,200)
LIGHT = (215,227,221)
C = ((113,93,70),(198,119,14),(26,106,222))
LABELS = ("R6 A    /    PALM","R6 B    /    PALM","R7 A    /    FLOW","R7 B    /    FLOW")


def limbs():
    """The 30 finger joints have identity local rotation on this official 22-link export."""
    _,_,foot = template()
    base = Path(os.environ["HYROOT"])/"scripts/gradio/static/assets/dump_wooden"
    def read(key,w=3,t=np.float32):
        path = base/(key+".bin")
        check(sha256(path)==SOURCE[key],"display checksum")
        return np.fromfile(path,t).reshape(-1,w)
    skin = read("skinIndice",4,np.uint16)
    weights = read("skinWeights",4)
    v,rest = read("v_template"),read("j_template")
    owner = skin[np.arange(len(skin)),weights.argmax(-1)]
    hands = []
    for side in (0,1):
        def belongs(i):
            return (i==20+side) | ((i>=22+15*side)&(i<37+15*side))
        mask = belongs(owner)
        check(mask.sum()==2299 and belongs(skin[mask][weights[mask]>0]).all(),"hand topology")
        pts = v[mask]-rest[20+side]
        # A 3D convex hull preserves every linear support extreme for rigid hands.
        hands.append(pts[ConvexHull(pts).vertices])
    return hands,foot


def motion(x,rest,parts,lows):
    hands,foot = parts
    c = decode201(x,rest)
    j,q = forward_kinematics(c["pose_mats"],rest,PARENTS,c["transl"])
    pts = pose(c)
    check(len(x)==len(lows)+20 and np.max(np.abs(pts[:,:22]-j))<1.e-5,"FK")
    curves = []
    for t in range(0,len(q),24):
        a = np.concatenate((q[t:t+24,7:9],q[t:t+24,10:12]),axis=-1)
        chunk = (a @ foot).transpose(0,1,3,2)+j[t:t+24,7:9,None]
        curves.append(chunk)
    feet = np.concatenate(curves)
    palms = [hand@q[:,20+i].transpose(0,2,1)+j[:,20+i,None] for i,hand in enumerate(hands)]
    values = np.stack([np.minimum(*[a[:,:,1].min(1) for a in palms]),feet[...,1].min((1,2))],1)
    check(np.max(np.abs(values[20:]-lows[:,1:]))<2.e-5,"rendered mesh mismatch")
    return pts,palms,feet,values


def camera(clips):
    # Lock one camera across all versions and all turns. Never follow a drifting root.
    anchor = clips[0][0][19]
    vec = anchor[16]-anchor[17]
    angle = math.atan2(-vec[2],vec[0])
    xz = anchor[0,[0,2]]
    points = np.concatenate([p.reshape(-1,3) for p,*_ in clips])
    values = []
    for angle in (angle,angle+math.pi/2):
        a,b = math.cos(angle),-math.sin(angle)
        u = (points[:,0]-xz[0])*a+(points[:,2]-xz[1])*b
        lo,hi = u.min()-.175,u.max()+.175
        zoom = min(185.,330./(hi-lo),248./max(1.33,points[:,1].max()+.14))
        values.append((a,b,xz[0],xz[1],.5*(lo+hi),zoom))
    return values


def draw(img,clip,t,cam):
    pts,palms,feet,_=clip
    j = pts[t]
    a,b,x,z,center,zoom=cam
    def project(v):
        u = (v[...,0]-x)*a+(v[...,2]-z)*b-center
        return np.stack((175.+u*zoom,263.-v[...,1]*zoom),-1).round().astype(np.int32)
    dots = project(j)
    depth = -j[:,0]*b+j[:,2]*a
    for i,k,side in sorted(PAIRS,key=lambda item:depth[item[0]]+depth[item[1]]):
        line(img,dots[i],dots[k],WHITE,9)
        line(img,dots[i],dots[k],C[side],5)
        if k<22:
            cv2.circle(img,dots[k],4,C[side],-1,cv2.LINE_AA)
    cv2.circle(img,dots[15],10,INK,-1,cv2.LINE_AA)
    line(img,dots[15],dots[22],(32,164,221),4)
    cv2.circle(img,dots[0],5,AQUA,-1,cv2.LINE_AA)
    for i in (0,1):
        for cloud in (feet[t,i],palms[i][t]):
            u = project(cloud)
            hull = cv2.convexHull(u)
            color = WARN if cloud[:,1].min()<-.05 else C[1+i]
            tint = tuple(int(.49*r+.51*255) for r in color)
            cv2.fillConvexPoly(img,hull,tint,cv2.LINE_AA)
            cv2.polylines(img,[hull],True,color,1,cv2.LINE_AA)
        cv2.circle(img,dots[20+i],4,C[1+i],-1,cv2.LINE_AA)
        cv2.circle(img,dots[20+i],2,WHITE,-1,cv2.LINE_AA)

def backdrop(row,cams):
    img = np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    img[:72]=INK
    text(img,"MOTION LAB    /    07      +      "+row["group"].upper(),20,26,.55,(186,226,201),2)
    text(img,row["line"],20,55,.61,WHITE,1)
    text(img,"LEFT",1102,27,.48,(255,215,120),2)
    text(img,"RIGHT",1186,27,.48,(112,179,255),2)
    text(img,"30 FPS",1334,27,.48,WHITE,2)
    text(img,row["key"],1410-11*len(row["key"]),55,.50,WHITE)
    for i,label in enumerate(LABELS):
        x = 360*i
        text(img,label,x+180,100,.59,AQUA if i>1 else INK,2,True)
        for side,y in enumerate((114,434)):
            panel=img[y:y+314,x+5:x+355]
            panel[:]=WHITE
            panel[263:]=(244,246,242)
            zoom=cams[side][-1]
            for m in (.5,1.,1.5):
                yp=263-round(zoom*m)
                line(panel,(0,yp),(349,yp),(240,242,239))
            line(panel,(0,263),(349,263),(156,171,161),2)
            for p in range(0,350,14):
                yp=263+round(.05*zoom)
                line(panel,(p,yp),(p+7,yp),(151,159,224))
            text(panel,("FRONT","SIDE")[side],12,24,.43,FAINT)
            text(panel,"-5 cm",283,292,.40,WARN)
            # Fixed zero mark. Root travel is never concealed by the camera.
            marker=round(175.-cams[side][-2]*zoom)
            line(panel,(marker,257),(marker,267),AQUA,2)
    return img


def render(dest,row,clips):
    length = row["frames"]
    check(len(clips)==4 and all(len(x[0])==length for x in clips),"four synchronized motion tracks")
    check(all(np.max(abs(x[0][:20]-clips[0][0][:20]))<.00002 for x in clips),"history mismatch")
    cams = camera(clips)
    static = backdrop(row,cams)
    path = dest/"videos"/(row["key"]+".mp4")
    if path.exists():
        return check_video(path,length)
    tmp = path.with_suffix(".work.mp4")
    cmd = ["ffmpeg","-nostdin","-v","error","-threads","1","-filter_threads","1",
           "-f","rawvideo","-pixel_format","bgr24","-video_size","1440x880","-framerate","30",
           "-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
           "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t in range(length):
            img = static.copy()
            for i,clip in enumerate(clips):
                x=i*360
                for side,y in enumerate((114,434)):
                    draw(img[y:y+314,x+5:x+355],clip,t,cams[side])
                j=clip[0][t]
                w=100*j[20:22,1].min()
                h,f=100*clip[3][t]
                text(img,f"Hip {j[0,1]*100:.1f}    /    Wrist {w:+.1f} cm",x+180,772,.49,
                     WARN if w< -5 else INK,1,True)
                text(img,f"Hand {h:+.1f}     /     Foot {f:+.1f} cm",x+180,799,.51,
                     WARN if min(h,f)< -5 else AQUA,1,True)
                if t>=20 and 20 in row["joins"]:
                    line(img,(x+62,820),(x+298,820),LIGHT,2)
                    d=clip[3][20:,1]
                    chart=np.stack([np.linspace(x+62,x+298,len(d)),820.-np.clip(100*d,-16,12)],-1)
                    chart=chart.round().astype("int32")
                    cv2.polylines(img,[chart],False,AQUA if d.min()>=-.05 else WARN,1,cv2.LINE_AA)
                    cv2.circle(img,chart[t-20],3,INK,-1,cv2.LINE_AA)
            turn = sum(t>=f for f in row["joins"])
            label = "HISTORY" if not turn else "TURN "+str(turn)
            text(img,f"{label}     {(t-20)/30:+.2f} s",20,863,.55,INK,2)
            text(img,f"{t+1} / {length}",1310,863,.49,FAINT)
            line(img,(273,856),(1275,856),LIGHT,6)
            line(img,(273,856),(273+round(t*1002/(length-1)),856),AQUA,6)
            for pos in row["joins"]:
                px=273+round(pos*1002/(length-1))
                line(img,(px,844),(px,868),C[2],3)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        check(proc.wait()==0, "FFmpeg failed")
    result = check_video(tmp,length)
    tmp.replace(path)
    return result
