"""Render local, timestamp-matched surface evidence. Only flat raster images enter this HTML."""
import argparse
import base64
import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from round1.codec import PARENTS, check, decode201, forward_kinematics, read_npz, sha256
from round3.protocol import load_json
from . import crossings, gaps
from .compare import ROLES
from .data import root, parent
from .surface import folder


MODELS=(7,8)
COLORS=((117,149,170),(43,135,213),(242,137,55))
WIDTH,HEIGHT=864,664
SHAPE=(648,498)


def witnesses(first,second):
    """Return 3-D points satisfying the strict interior test from crossings.py."""
    a,b=first.mean(1),second.mean(1)
    bound=(np.linalg.norm(first-a[:,None],axis=2).max()
           +np.linalg.norm(second-b[:,None],axis=2).max()+1.e-10)
    pairs=cKDTree(a).sparse_distance_matrix(cKDTree(b),bound,output_type="coo_matrix")
    x,y=first[pairs.row],second[pairs.col]
    ok=((x.max(1)>=y.min(1))&(x.min(1)<=y.max(1))).all(1)
    x,y=x[ok],y[ok]
    def points(u,v):
        start=v[:,0]
        ab=v[:,1]-start
        ac=v[:,2]-start
        normal=np.cross(ab,ac)
        norm=np.linalg.norm(normal,axis=1)
        signed=((u-start[:,None])*normal[:,None]).sum(-1)
        other=np.roll(signed,-1,axis=1)
        i,j=np.where((signed*other<0)&(np.minimum(abs(signed),abs(other))>1.e-5*norm[:,None]))
        t=(signed[i,j]/(signed[i,j]-other[i,j]))[:,None]
        hit=u[i,j]*(1-t)+u[i,(j+1)%3]*t
        p=hit-start[i]
        a=(np.cross(p,ac[i])*normal[i]).sum(1)
        b=(np.cross(ab[i],p)*normal[i]).sum(1)
        sq=(normal[i]**2).sum(1)
        return hit[(a>1.e-5*sq)&(b>1.e-5*sq)&(a+b<.99999*sq)]
    both=np.concatenate([points(x,y),points(y,x)])
    check(bool(len(both))==crossings.intersects(first,second),"disagree with strict crossing test")
    return both


def raster(image,depth,v,faces,color):
    """Orthographic z-buffer. Shade from interpolated vertex lighting."""
    tri=v[faces]
    normals=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    ns=np.zeros_like(v)
    for i in range(3):
        np.add.at(ns,faces[:,i],normals)
    ns/=np.maximum(np.linalg.norm(ns,axis=-1,keepdims=True),1.e-12)
    ns*=np.where(ns[:,2:3]>=0.,1.,-1.)
    lambert=np.maximum(0.,ns@np.array([-.39,-.61,.69]))
    intensity=.54+.48*lambert+.12*ns[:,2]**2
    shine=24.*np.maximum(0.,ns@np.array([-.2,-.30,.932]))**18
    light=intensity[:,None]*np.array(color)+shine[:,None]
    # Bound scratch use for narrow, nearly edge-on triangles.
    lo=np.maximum(np.ceil(tri[:,:,:2].min(1)).astype(int),[0,0])
    hi=np.minimum(np.floor(tri[:,:,:2].max(1)).astype(int),[WIDTH-1,HEIGHT-1])
    size=np.maximum(0,hi-lo+1)
    areas=size.prod(1)
    origin=tri[:,0]
    edge=tri[:,1]-origin
    across=tri[:,2]-origin
    det=edge[:,0]*across[:,1]-edge[:,1]*across[:,0]
    areas[abs(det)<1.e-10]=0
    for batch in range(0,len(tri),900):
        nums=areas[batch:batch+900]
        f=np.repeat(np.arange(batch,batch+len(nums)),nums)
        j=np.arange(len(f))-np.repeat(nums.cumsum()-nums,nums)
        x,y=lo[f,0]+j%size[f,0],lo[f,1]+j//size[f,0]
        dx,dy=x-origin[f,0],y-origin[f,1]
        a=(dx*across[f,1]-dy*across[f,0])/det[f]
        b=(edge[f,0]*dy-edge[f,1]*dx)/det[f]
        use=(a>=-1.e-9)&(b>=-1.e-9)&(a+b<=1.000000001)
        x,y,a,b,f=(arr[use] for arr in (x,y,a,b,f))
        z=origin[f,2]+a*edge[f,2]+b*across[f,2]
        np.maximum.at(depth,(y,x),z)
        top=(depth[y,x]==z)
        a,b,f=a[top,None],b[top,None],f[top]
        value=(light[faces[f,0]]*(1-a-b)+light[faces[f,1]]*a+light[faces[f,2]]*b)
        image[y[top],x[top]]=np.clip(value,0,255).astype(np.uint8)


def render(part,angle,vertical,hits,ground,scale,topology):
    # Horizontal centering is independent. The paired images share direction, scale and vertical center.
    c,s=np.cos(angle),np.sin(angle)
    axes=np.array([[c,0,-s],[0,-1,0],[s,0,c]])
    bodies=[(axis,xyz@axes) for axis,xyz in part]
    merged=np.concatenate([v for i,v in bodies])
    off=np.array([WIDTH*.5-.5*(merged[:,0].min()+merged[:,0].max())*scale,
                  HEIGHT*.5+vertical*scale,0])
    img=np.full((HEIGHT,WIDTH,3),[245,249,249],np.uint8)
    depth=np.full((HEIGHT,WIDTH),-np.inf)
    if ground:
        img[int(off[1]):]=[228,239,238]
        img[int(off[1]+.05*scale):]=[251,232,233]
    for i,v in bodies:
        raster(img,depth,v*scale+off,topology[i],COLORS[i])
    pic=Image.fromarray(img)
    draw=ImageDraw.Draw(pic)
    if ground:
        y=off[1]
        draw.line((0,y,WIDTH,y),fill=(26,108,94),width=3)
        for x in range(0,WIDTH,22):
            draw.line((x,y+.05*scale,x+12,y+.05*scale),fill=(195,51,64),width=3)
    for x,y,_ in hits@axes*scale+off:
        draw.ellipse((x-4,y-4,x+4,y+4),fill=(220,19,66),outline=(255,248,250),width=1)
    out=io.BytesIO()
    pic.resize(SHAPE,Image.Resampling.LANCZOS).save(out,format="JPEG",quality=92,subsampling=0)
    return base64.b64encode(out.getvalue()).decode("ascii")


@lru_cache(None)
def assets():
    return gaps.assets(),crossings.topology(),crossings.material()


def inputs(row,seed):
    code,tag=row["ids"][0],row["tag"]
    records=[]
    for m in MODELS:
        role=ROLES[(m-6)*2+seed]
        arm=row["reports"][(m-6)*2+seed]
        p=folder(role,tag,"centered")/"motions"/(code+".npz")
        check(arm["role"]==role and arm["hashes"]==[sha256(p)],"stale review row")
        z=read_npz(p)
        check(np.array_equal(z["rest"],assets()[0][0]),"wrong body")
        with np.load((root()/"centered" if m==8 else parent()/"http")/role/"surface"/(tag+".npz"),
                     allow_pickle=False) as f:
            lows=f[code][:,1].copy()
        records.append((role,z,lows))
    check(np.array_equal(records[0][1]["past"],records[1][1]["past"]),"different history")
    return records


def geometry(z,ix,mode):
    (rest,head,left,right),_,_=assets()
    c=decode201(np.concatenate((z["past"],z["native"]))[np.array(ix)+20],rest)
    j,r=forward_kinematics(c["pose_mats"].astype(float),rest,PARENTS,c["transl"])
    pts={1:left@r[:,20].transpose(0,2,1)+j[:,20:21],
         2:right.data@r[:,21].transpose(0,2,1)+j[:,21:22]}
    if mode=="salute":
        pts[0]=sum(v@r[:,k].transpose(0,2,1)+w*j[:,k:k+1] for k,w,v in head)
    return pts


def pair(row,seed):
    _,topo,marks=assets()
    mode=row["group"]
    floor=mode=="hands"
    code=row["ids"][0]
    records=inputs(row,seed)
    if floor:
        ix=sorted({-1,0,1,2,3,*[int(np.argmin(t)) for _,_,t in records]})
    else:
        marker=marks[records[-1][0]][mode]["cases"][code]
        ix=marker["indices"]
        check(len(ix)>0,"empty registered events")
    pos=[geometry(z,ix,mode) for role,z,_ in records]
    anchor=decode201(records[0][1]["past"],assets()[0][0])["joints"][-1]
    vec=anchor[16]-anchor[17]
    yaw=float(np.arctan2(vec[2],vec[0]))
    result=[]
    for step,t in enumerate(ix):
        parts=[]
        signs=[]
        stats=[]
        if floor:
            # Same side for the two versions. Use whichever side reaches a lower point in the pair.
            chosen=min((1,2),key=lambda side:min(p[side][step,:,1].min() for p in pos))
        for i,(role,z,lows) in enumerate(records):
            p=pos[i]
            if floor:
                hand=p[chosen][step]
                level=float(hand[:,1].min())
                both=min(p[v][step,:,1].min() for v in (1,2))
                if t>=0:
                    check(abs(float(lows[t])-both)<2.e-5,"display LBS height mismatch")
                parts.append([(chosen,hand)])
                signs.append(hand[hand[:,1].argmin()][None])
                stats.append(dict(level=round(level*100,2),side=chosen))
            else:
                other=int(mode=="clap")
                first,second=p[2][step],p[other][step]
                pts=witnesses(first[topo[2]],second[topo[other]])
                if i==1:
                    check(bool(len(pts))==marker["cross"][step],"wrong event")
                gap=float(cKDTree(first).query(second)[0].min())
                parts.append([(2,first),(other,second)])
                signs.append(pts)
                stats.append(dict(cross=bool(len(pts)),gap=round(gap*1000,2)))
        all_v=np.concatenate([v for b in parts for k,v in b])
        ymin,ymax=all_v[:,1].min(),all_v[:,1].max()
        if floor:
            ymin,ymax=min(ymin,-.077),max(.09,ymax)
        radius=max(np.linalg.norm(np.ptp(np.concatenate([v for _,v in b])[:,[0,2]],axis=0))
                   for b in parts)
        scale=min((HEIGHT-90)/(ymax-ymin),(WIDTH-90)/max(.08,radius))
        for st,obj,h in zip(stats,parts,signs):
            st["images"]=[render(obj,a,.5*(ymin+ymax),h,floor,scale,topo)
                          for a in (yaw,yaw+np.pi/2)]
        result.append(dict(frame=int(t)+21,cm=round(WIDTH*100/scale,2),sides=stats))
    return result


def targets():
    p=root()/"review"/"manifest.json"
    m=load_json(p)
    selected=[(i,r) for i,r in enumerate(m["clips"],1)
              if r["group"] in ("clap","hands","salute") and r["tag"]!="swap"]
    check([i for i,r in selected]==[7,9,11,*range(29,35),45,46],"wrong review")
    return selected


def evidence():
    return dict(manifest=sha256(root()/"review"/"manifest.json"),source=sha256(Path(__file__)),
                marks=sha256(root()/"crossings.json"),faces=crossings.FACES)


def material():
    d=root()/"hand_detail"
    d.mkdir(exist_ok=True)
    for i,row in targets():
        target=d/f"{i:02d}.json"
        if not target.exists():
            item=dict(number=i,key=row["key"],mode=row["group"],prompts=row["prompts"],
                      events=[pair(row,seed) for seed in (0,1)],source=evidence())
            with target.open("x",encoding="utf8") as f:
                json.dump(item,f,ensure_ascii=False,allow_nan=False,separators=(",",":"))
        doc=load_json(target)
        check(doc["source"]==evidence() and doc["key"]==row["key"],"changed detail settings")
        print("DETAIL",i,[len(items) for items in doc["events"]],target.stat().st_size,flush=True)


def package(write):
    html=Path(__file__).with_name("handview.html").read_text(encoding="utf8")
    check(html.count("@@DETAIL@@")==1 and "https://" not in html and "http://" not in html,
          "offline template")
    items=[]
    total=0
    for number,row in targets():
        obj=load_json(root()/"hand_detail"/f"{number:02d}.json")
        check(obj["key"]==row["key"] and obj["number"]==number and obj["source"]==evidence()
              and len(obj["events"])==2 and obj["mode"]==row["group"],"detail mismatch")
        for series in obj["events"]:
            check(series and [f["frame"] for f in series]==sorted(set(f["frame"] for f in series)),
                  "event ordering")
            for event in series:
                check(len(event["sides"])==2 and 20<=event["frame"]<=row["frames"],"time or arms")
                for arm in event["sides"]:
                    check(len(arm["images"])==2,"views")
                    for src in arm["images"]:
                        with Image.open(io.BytesIO(base64.b64decode(src,validate=True))) as im:
                            check(im.size==SHAPE and im.format=="JPEG","raster")
                            im.load()
                            total+=1
        items.append(obj)
    data=json.dumps(items,ensure_ascii=False,separators=(",",":"),allow_nan=False)
    payload=html.replace("@@DETAIL@@",data.replace("<",r"\u003c")).encode("utf8")
    file=root()/"Hands_Offline.html"
    if write:
        with file.open("xb") as f:
            f.write(payload)
    check(sha256(file)==hashlib.sha256(payload).hexdigest(),"different hand page")
    print("HAND_BUNDLE_OK",len(items),total//4,total,len(payload),sha256(file))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("render","package","verify"))
    a=parser.parse_args()
    if a.mode=="render":
        material()
    else:
        package(a.mode=="package")
