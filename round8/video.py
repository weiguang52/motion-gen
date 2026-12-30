"""Two matched seeds, three versions, synchronized front/side and relative pelvis heading."""
import subprocess
import math
from pathlib import Path
import numpy as np
import cv2

from round1.codec import check,decode201
from round3.metrics import yaw,wrap
from round4.videos import PAIRS,WIDTH,HEIGHT,text,line,check_video
from round7.video import limbs,motion as original,WHITE,INK,FAINT,BG,AQUA,WARN,LIGHT,C

LABELS=("R6   A","R6   B","R7   A","R7   B","R8   A","R8   B")


def motion(x,rest,parts,lows):
    trace=yaw(decode201(x,rest)["pose_mats"])
    return (*original(x,rest,parts,lows),wrap(trace-trace[19]))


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
        zoom = min(173.,219./(hi-lo),241./max(1.33,points[:,1].max()+.14))
        values.append((a,b,xz[0],xz[1],.5*(lo+hi),zoom))
    return values


def draw(img,clip,t,cam):
    pts,palms,feet,_,_=clip
    j = pts[t]
    a,b,x,z,center,zoom=cam
    def project(v):
        u = (v[...,0]-x)*a+(v[...,2]-z)*b-center
        return np.stack((117.+u*zoom,257.-v[...,1]*zoom),-1).round().astype(np.int32)
    dots = project(j)
    depth = -j[:,0]*b+j[:,2]*a
    for i,k,side in sorted(PAIRS,key=lambda item:depth[item[0]]+depth[item[1]]):
        line(img,dots[i],dots[k],WHITE,8)
        line(img,dots[i],dots[k],C[side],4)
        if k<22:
            cv2.circle(img,dots[k],4,C[side],-1,cv2.LINE_AA)
    cv2.circle(img,dots[15],8,INK,-1,cv2.LINE_AA)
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

def panels(i):
    return 4+i//2*480,71+i%2*383


def backdrop(row,cams):
    img=np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    img[:65]=INK
    text(img,"MOTION LAB    /    08      +      "+row["group"].upper(),20,24,.54,(186,226,201),2)
    text(img,row["line"],20,51,.59,WHITE,1)
    text(img,"LEFT",1102,25,.47,(255,215,120),2)
    text(img,"RIGHT",1186,25,.47,(112,179,255),2)
    text(img,"30 FPS",1334,25,.47,WHITE,2)
    text(img,row["key"],1420-11*len(row["key"]),51,.48,WHITE)
    for i,label in enumerate(LABELS):
        x,y=panels(i)
        img[y:y+377,x:x+472]=WHITE
        color=AQUA if i>=4 else FAINT
        img[y:y+4,x:x+472]=color
        text(img,label,x+13,y+28,.58,color,2)
        text(img,"FRONT",x+140,y+27,.42,FAINT)
        text(img,"SIDE",x+258,y+27,.42,FAINT)
        for j,cam in enumerate(cams):
            panel=img[y+35:y+331,x+j*237:x+235+j*237]
            panel[257:]=(244,246,242)
            zoom=cam[-1]
            for m in (.5,1.,1.5):
                yp=257-round(zoom*m)
                line(panel,(0,yp),(234,yp),(239,243,239))
            line(panel,(0,257),(234,257),(156,171,161),2)
            for p in range(0,235,12):
                yp=257+round(.05*zoom)
                line(panel,(p,yp),(p+6,yp),(139,149,220))
            marker=round(117.-cam[-2]*zoom)
            line(panel,(marker,251),(marker,261),AQUA,2)
            text(panel,"-5 cm",182,286,.36,WARN)
        img[y+36:y+330,x+235:x+237]=BG
    return img


def overlay(img,clip,t,cams,i):
    x,y=panels(i)
    for j,cam in enumerate(cams):
        draw(img[y+35:y+331,x+j*237:x+235+j*237],clip,t,cam)
    j=clip[0][t]
    hip=100*j[0,1]
    h,f=100*clip[3][t]
    angle=float(clip[4][t])
    ink=WARN if abs(angle)>90 else INK
    ax,ay=x+342,y+19
    cv2.circle(img,(ax,ay),12,LIGHT,1,cv2.LINE_AA)
    rad=math.radians(angle)
    line(img,(ax,ay),(ax+round(11*math.sin(rad)),ay-round(11*math.cos(rad))),ink,2)
    text(img,f"Yaw {angle:+.0f} deg",x+362,y+25,.43,ink,1)
    text(img,f"Hip {hip:.1f}",x+14,y+359,.48,INK,1)
    text(img,f"Hand {h:+.1f} cm",x+144,y+359,.48,WARN if h< -5 else AQUA,1)
    text(img,f"Foot {f:+.1f} cm",x+312,y+359,.48,WARN if f< -5 else INK,1)


def render(dest,row,clips):
    length = row["frames"]
    check(len(clips)==6 and all(len(x[0])==length for x in clips),"six synchronized motion tracks")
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
           "-crf","20","-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t in range(length):
            img = static.copy()
            for i,clip in enumerate(clips):
                overlay(img,clip,t,cams,i)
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
