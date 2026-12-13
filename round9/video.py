"""Two matched seeds, three versions, synchronized front/side and relative pelvis heading."""
import subprocess
import numpy as np
import cv2

from round1.codec import check,decode201,forward_kinematics,PARENTS
from round3.report import pose
from round3.metrics import yaw,wrap
from round4.videos import WIDTH,HEIGHT,text,line,check_video
from round7.video import limbs,WHITE,INK,FAINT,BG,AQUA,WARN,LIGHT,C
from round8.video import camera,panels,overlay

LABELS=("R6   A","R6   B","R8   A","R8   B","R9   A","R9   B")


def motion(x,rest,parts,lows):
    hands,foot = parts
    c = decode201(x,rest)
    j,q = forward_kinematics(c["pose_mats"],rest,PARENTS,c["transl"])
    pts = pose(c)
    check((lows is None or len(x)==len(lows)+20) and np.max(np.abs(pts[:,:22]-j))<1.e-5,"FK")
    curves = []
    for t in range(0,len(q),24):
        a = np.concatenate((q[t:t+24,7:9],q[t:t+24,10:12]),axis=-1)
        chunk = (a @ foot).transpose(0,1,3,2)+j[t:t+24,7:9,None]
        curves.append(chunk)
    feet = np.concatenate(curves)
    palms = [hand@q[:,20+i].transpose(0,2,1)+j[:,20+i,None] for i,hand in enumerate(hands)]
    values = np.stack([np.minimum(*[a[:,:,1].min(1) for a in palms]),feet[...,1].min((1,2))],1)
    if lows is not None:
        check(np.max(np.abs(values[20:]-lows[:,1:]))<2.e-5,"rendered mesh mismatch")
    trace=yaw(c["pose_mats"])
    return pts,palms,feet,values,wrap(trace-trace[19])


def backdrop(row,cams):
    img=np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    img[:65]=INK
    text(img,"MOTION LAB    /    09      +      "+row["group"].upper(),20,24,.54,(186,226,201),2)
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
           "-crf","19","-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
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
