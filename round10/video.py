"""Four versions, two seeds, one clock and camera."""
import subprocess
import math
import json

import numpy as np
import cv2

from round1.codec import check, sha256
from round4.videos import text, line
from round7.video import limbs, WHITE, INK, FAINT, BG, AQUA, WARN, LIGHT, C
from round8.video import camera, draw
from round9.video import motion

WIDTH, HEIGHT = 1920, 880
LABELS = tuple(f"R{v}   {label}" for v in (6, 8, 9, 10) for label in "AB")


def panels(i):
    return 4+i//2*480, 71+i%2*383


def check_video(path, n):
    proc = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
        "stream=nb_read_frames,width,height,codec_name,r_frame_rate,pix_fmt", "-of", "json", str(path)])
    info = json.loads(proc)["streams"][0]
    check((info["codec_name"], info["r_frame_rate"], int(info["nb_read_frames"]),
           info["width"], info["height"], info["pix_fmt"]) == ("h264", "30/1", n, WIDTH, HEIGHT, "yuv420p"),
          "invalid video "+path.name)
    return dict(**info, sha256=sha256(path))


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


def backdrop(row,cams):
    img=np.full((HEIGHT,WIDTH,3),BG,np.uint8)
    img[:65]=INK
    text(img,"MOTION LAB    /    10      +      "+row["group"].upper(),20,24,.54,(186,226,201),2)
    text(img,row["line"],20,51,.59,WHITE,1)
    text(img,"LEFT",1582,25,.47,(255,215,120),2)
    text(img,"RIGHT",1666,25,.47,(112,179,255),2)
    text(img,"30 FPS",1814,25,.47,WHITE,2)
    text(img,row["key"],1900-11*len(row["key"]),51,.48,WHITE)
    for i,label in enumerate(LABELS):
        x,y=panels(i)
        img[y:y+377,x:x+472]=WHITE
        color=AQUA if i>=6 else FAINT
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
    check(len(clips)==8 and all(len(x[0])==length for x in clips),"eight synchronized motion tracks")
    check(all(np.max(abs(x[0][:20]-clips[0][0][:20]))<.00002 for x in clips),"history mismatch")
    cams = camera(clips)
    static = backdrop(row,cams)
    path = dest/"videos"/(row["key"]+".mp4")
    if path.exists():
        return check_video(path,length)
    tmp = path.with_suffix(".work.mp4")
    cmd = ["ffmpeg","-nostdin","-v","error","-threads","1","-filter_threads","1",
           "-f","rawvideo","-pixel_format","bgr24","-video_size","1920x880","-framerate","30",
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
            text(img,f"{t+1} / {length}",1780,863,.49,FAINT)
            line(img,(273,856),(1745,856),LIGHT,6)
            line(img,(273,856),(273+round(t*1472/(length-1)),856),AQUA,6)
            for pos in row["joins"]:
                px=273+round(pos*1472/(length-1))
                line(img,(px,844),(px,868),C[2],3)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        check(proc.wait()==0, "FFmpeg failed")
    result = check_video(tmp,length)
    tmp.replace(path)
    return result
