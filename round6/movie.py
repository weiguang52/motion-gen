"""Synchronized FK renders. All views use the same ground plane and camera frame."""
import math
import subprocess

import cv2
import numpy as np

from round1.codec import check
from round4.videos import (WIDTH, HEIGHT, PAIRS, COLOR, TEAL, GRAY, WHITE, DARK, BG,
                           text, line, check_video)

RED = (49, 60, 205)
SKY = (245, 222, 149)


def view(img, joints, direction, tip, cx, cz):
    cs, sn = math.cos(direction), math.sin(direction)
    # The same world anchor is used in all three panels. Do not recenter a
    # bad rise, lift the feet to the floor, or track the root with the camera.
    def project(data):
        x, y, z = data.T
        return np.stack([235.+130.*(cs*(x-cx)-sn*(z-cz)),268.-130.*y],-1).round().astype(np.int32)

    pts = project(joints)
    depth = joints[:,0]*sn+joints[:,2]*cs
    for a,b,k in sorted(PAIRS,key=lambda p: depth[p[0]]+depth[p[1]]):
        line(img,pts[a],pts[b],WHITE,9)
        line(img,pts[a],pts[b],COLOR[k],5)
        if b<22:
            cv2.circle(img,pts[b],4,COLOR[k],-1,cv2.LINE_AA)
    if tip is not None:
        for i in range(2):
            cloud = tip[i]
            hull = cv2.convexHull(project(cloud))
            tint = tuple(int(.55*c+.45*255) for c in COLOR[i+1])
            cv2.fillConvexPoly(img,hull,tint,cv2.LINE_AA)
            cv2.polylines(img,[hull],True,COLOR[i+1],1,cv2.LINE_AA)
    for i in range(2):
        color = COLOR[i+1] if joints[20+i,1]>=-.05 else RED
        cv2.circle(img,pts[20+i],6,color,-1,cv2.LINE_AA)
        cv2.circle(img,pts[20+i],2,WHITE,-1,cv2.LINE_AA)
    cv2.circle(img,pts[15],11,DARK,-1,cv2.LINE_AA)
    line(img,pts[15],pts[22],(45,164,221),4)
    cv2.circle(img,pts[0],5,TEAL,-1,cv2.LINE_AA)


def backdrop(row):
    base = np.full((HEIGHT,WIDTH,3),BG,dtype=np.uint8)
    base[:77] = DARK
    text(base, "T2M    /    06     +     "+row["tag"].upper()+"      "+row["id"],22,29,.62,SKY,2)
    text(base, row["prompt"],22,59,.60,WHITE)
    text(base,"LEFT",1124,29,.49,(255,214,120),2)
    text(base,"RIGHT",1206,29,.49,(113,189,255),2)
    text(base,"30 FPS",1330,29,.49,WHITE)
    text(base,"Same prefix    /    same noise",1118,58,.50,WHITE)
    for i,label in enumerate(row["labels"]):
        x = 480*i
        text(base,label,x+240,108,.64,TEAL if i else DARK,2,True)
        for k,y in enumerate((122,447)):
            img=base[y:y+319,x+5:x+475]
            img[:]=WHITE
            img[268:]=[244,245,239]
            for a in range(1,4):
                line(img,(0,268-65*a),(469,268-65*a),(245,244,239))
            line(img,(0,268),(469,268),(157,168,155),2)
            for u in range(0,470,14):
                line(img,(u,275),(u+8,275),(157,155,227))
            text(img,("FRONT","SIDE")[k],12,24,.42,GRAY)
            text(img,"-5 cm",410,291,.38,RED)
    return base


def render(dest,row,clips):
    path = dest/"videos"/(row["key"]+".mp4")
    length = row["n"]+20
    static = backdrop(row)
    if path.exists():
        return dict(**row,file="videos/"+path.name,video=check_video(path,length))
    tmp = path.with_suffix(".work.mp4")
    cmd = ["ffmpeg","-nostdin","-v","error","-threads","1","-filter_threads","1",
           "-f","rawvideo","-pixel_format","bgr24","-video_size","1440x880","-framerate","30",
           "-i","pipe:0","-an","-c:v","libx264","-threads","2","-preset","veryfast",
           "-crf","18","-pix_fmt","yuv420p","-movflags","+faststart","-y",str(tmp)]
    ref = clips[0][0][19]
    vec = ref[16]-ref[17]
    angle = math.atan2(-vec[2],vec[0])
    cx,cz = ref[0,[0,2]]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for t in range(length):
            img = static.copy()
            for i,(pts,tips,lows) in enumerate(clips):
                x = 480*i
                j = pts[t]
                for side,y in enumerate((122,447)):
                    panel = img[y:y+319,x+5:x+475]
                    view(panel,j,angle+side*math.pi/2,None if tips is None else tips[t],cx,cz)
                wrist = j[20:22,1].min()*100
                text(img,f"Pelvis {j[0,1]*100:.1f} cm     |     Wrist {wrist:+.1f} cm",x+240,790,
                     .51,RED if wrist < -5 else DARK,1,True)
                if t>=20 and lows is not None:
                    a,b = lows[t-20]*100
                    text(img,f"Hand mesh {a:+.1f}     |     Foot mesh {b:+.1f} cm",x+240,813,.46,
                         RED if min(a,b)<-5 else TEAL,1,True)
                else:
                    text(img,"Observed history" if t<20 else "Joint FK   /   study rig",
                         x+240,813,.46,GRAY,1,True)
            stage = "HISTORY" if t<20 else "JOIN" if t<23 else "MOTION"
            text(img,f"{stage}   {(t-20)/30:+.2f} s",22,856,.58,TEAL if t<20 else DARK,2)
            text(img,f"{t+1} / {length}",1300,856,.5,GRAY)
            line(img,(275,850),(1270,850),(219,224,214),6)
            line(img,(275,850),(275+int(t*995/(length-1)),850),TEAL,6)
            mark = 275+int(20*995/(length-1))
            line(img,(mark,839),(mark,861),COLOR[2],3)
            proc.stdin.write(img.tobytes())
        proc.stdin.close()
        check(proc.wait()==0, "ffmpeg failed")
    result = check_video(tmp,length)
    tmp.replace(path)
    return dict(**row,file="videos/"+path.name,video=result)
