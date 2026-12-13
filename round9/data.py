"""Derive isolated local 30 Hz training candidates. No evaluation clips or labels."""
import os
import re
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from round1.benchmark import actor, token
from round1.codec import body, check, check_canonical, decode272, sha256, rotation_matrix
from round3.compose import PARTS, VERBS, redact
from round3.protocol import DATA, PACK, load_json, write
from round5.clean import digest
from round7.bank import parts
from round8.data import root as parent, lineage, TEXT
from round8.quality import kinematics


def root():
    n=Path(os.environ["N"]).resolve()
    check(n.parent==parent().parent and n.name.startswith("round9_"),"isolated output")
    return n


def eligible():
    held,prior,index=lineage()
    prior.update(r["group"] for r in load_json(parent()/"delta/manifest.json")["rows"])
    for row in index.values():
        if (row["mirrored"].lower()=="false" and row["split"]=="train" and float(row["fps"])==30.
                and token(row["source_group"]) not in prior and not {actor(row),token(row["source_group"])} & held):
            yield row


# Lexical patterns identify topic for DATA ANNOTATION only. Not imported by the generator.
PATTERNS=dict(wave=r"\bwav(?:es?|ing)|waiv(?:ing|es?)|farewell|good ?bye|greet|hand.{0,10}(?:back and forth|side to side)",
              clap=r"\bclap|applau",salute=r"\bsalut")
EXCLUDE=r"chair|floor|kneel|bench|table|furniture|wall|stool|\blie[s ]|lying|push[\s-]?up|bowing|swim|flap|bird|chicken|guitar|jumping jack|cartwheel|pushes|ground|leans? (?:against|on)"


def annotations(row):
    lines=[s.split("#")[0].lower() for s in (DATA/row["text_path"]).read_text().splitlines()]
    if any(re.search(EXCLUDE,s) for s in lines):
        return {}
    return {k:matches for k,pat in PATTERNS.items() if (matches:=[s for s in lines if re.search(pat,s)])}


def native(row,rest):
    c=decode272(np.load(DATA/row["motion_path"],allow_pickle=False),rest)
    check(np.linalg.norm(c["position_residual"],axis=-1).mean()<.001,"FK disagreement")
    return c


def local(q,names):
    ids=sorted(j for k in names for j in PARTS[k])
    check(rotation_matrix(q[:,ids]),"invalid rotations")
    x=redact(dict(joint_ids=ids,pose_mats=q[:,ids]),names)["hy"][:,75:135]
    mask=parts(names)
    check(not x[:,~mask.repeat(6).astype(bool)].any(),"leakage")
    return x,mask


def trajectories(q,rest):
    x,mask=local(q,["head","left_arm","right_arm"])
    _,p=kinematics(x,mask,rest)
    return gaussian_filter1d(p,1.,axis=0)


def turning(v):
    # Estimate reliable excursions over arbitrary physical channels.
    u=np.asarray(v,dtype=float)
    peak=find_peaks(u,prominence=.042,distance=4)[0]
    trough=find_peaks(-u,prominence=.042,distance=4)[0]
    ix=np.sort(np.r_[peak,trough])
    if len(ix)<2:
        return 0.,0
    step=np.abs(np.diff(u[ix]))
    return float(np.median(step)),len(ix)-1


def inventory():
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    hits=[]
    for row in eligible():
        labels=annotations(row)
        if not labels:
            continue
        c=native(row,rest)
        p=trajectories(c["pose_mats"],rest)
        for kind,desc in labels.items():
            if kind=="clap":
                gap=np.linalg.norm(p[:,8]-p[:,9],axis=1)
                a,n=turning(gap)
                if n>=2 and np.min(gap)<.24:
                    hits.append([kind,row["id"],0,len(gap),len(gap),round(a*100),n,round(np.min(gap)*100),desc])
                continue
            for side in (0,1):
                w=p[:,8+side]
                gap=np.linalg.norm(w-p[:,3],axis=1)
                h=(w[:,1]>p[:,4+side,1]-.07)&(w[:,1]>p[:,6+side,1])
                if kind=="salute":
                    h&=(gap<.32)
                if h.sum()<8:
                    continue
                runs=np.split(np.where(h)[0],np.where(np.diff(np.where(h)[0])>9)[0]+1)
                for ix in runs:
                    start,end=int(ix[0]),int(ix[-1])+1
                    a,n=turning(w[start:end,0])
                    if (n>=2 and a>.065 and len(ix)>21) or (kind=="salute" and len(ix)>=8):
                        hits.append([kind+"_"+"lr"[side],row["id"],start,end,len(w),round(a*100),n,
                                     round(100*np.min(gap[ix])),desc])
    write(root()/"candidates.json",hits)
    print("ANNOTATION",Counter(v[0] for v in hits))


# Explicit audit decisions in 30 Hz train coordinates. Bilateral donors can
# supply a single arm. Never count or train the other arm as another source.
CROPS="""wave_r 002497 15 105
wave_r 005894 63 153
wave_r 006510 92 204
wave_r 007789 71 166
wave_r 005251 13 106
wave_r 014355 68 179
wave_l 006643 42 137
wave_l 006415 76 184
wave_l 004221 84 199
wave_l 005843 0 75
wave_l 007501 60 177
wave_l 014373 0 80
salute_r 003318 139 222
salute_r 005395 79 174
clap 001951 20 116
clap 008999 85 179
clap 009461 5 100
clap 011117 6 110"""


def screen():
    rows={r["id"]:r for r in eligible()}
    seen=set()
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    for line in CROPS.splitlines():
        key,sid,a,b=line.split()
        a,b=int(a),int(b)
        row=rows[sid]
        g=token(row["source_group"])
        check(g not in seen,"duplicate source")
        seen.add(g)
        topic=key.split("_")[0]
        check(annotations(row).get(topic),"missing text evidence")
        c=native(row,rest)
        check(0<=a<b<=len(c["joints"]) and 65<=b-a<=120,"short segment bounds")
        crop=body(c["pose_mats"][a:b],c["transl"][a:b],rest)
        check_canonical(crop)
        q=crop["pose_mats"]
        pos=trajectories(q,rest)
        names=(["left_arm","right_arm"] if key=="clap" else
               ["left_arm" if key.endswith("_l") else "right_arm"])
        wrist=8 if key.endswith("_l") else 9
        hands=[20 if name=="left_arm" else 21 for name in names]
        check(crop["joints"][:,hands,1].min()>.23,"low or supporting hand")
        w=pos[:,wrist]
        dist=np.linalg.norm(w-pos[:,3],axis=1)
        if topic=="salute":
            near=((dist<.32)&(w[:,0]<-.02)&(w[:,1]>pos[:,3,1]-.19)).sum()
            check(near>=10 and np.ptp(w[:,1])>.21,"head approach")
            obs=dict(near_frames=int(near))
        else:
            vs=np.linalg.norm(pos[:,8]-pos[:,9],axis=1) if len(names)==2 else w[:,0]
            amp,n=turning(vs)
            if len(names)==1:
                check((w[:,1]>pos[:,wrist-4,1]-.09).sum()>21 and amp>.065,"weak arm")
            else:
                check(vs.min()<.19 and amp>.035,"poor closure")
            check(n>=2,"missing directional changes")
            obs=dict(median_excursion=round(amp,5),excursions=n)
        x,mask=local(q,names)
        forms=TEXT if key=="salute_r" else ["A person "+v+"." for v in VERBS[key]]
        meta=dict(id="short_"+sid,source_id=sid,group=g,actor=actor(row),
                  segment=[a,b],frames=b-a,fps=30,scope="noncommercial_research/local_only",
                  split="train",source="AMASS/272v2",
                  support=False,parts=names,forms=forms,key=key,observations=obs,
                  raw=sha256(DATA/row["motion_path"]),annotation=sha256(DATA/row["text_path"]))
        yield meta,x,mask


def freeze():
    entries=list(screen())
    dest=root()/"short"
    dest.mkdir(exist_ok=False)
    rows=[]
    for m,x,_ in entries:
        f=dest/(m["id"]+".npy")
        np.save(f,x,allow_pickle=False)
        rows.append(dict(**m,sha256=sha256(f)))
    result=dict(source=sha256(Path(__file__)),parent=sha256(parent()/"delta/manifest.json"),
                rows=rows,digest=digest(rows),held_overlap=0,old_overlap=0,groups=len(rows),
                actors=len({m["actor"] for m in rows}),frames=sum(m["frames"] for m in rows),
                counts=Counter(m["key"] for m in rows))
    write(dest/"manifest.json",result)
    print("SHORT",result["groups"],result["actors"],result["frames"],result["counts"])


def load_delta():
    dest=root()/"short"
    plan=load_json(dest/"manifest.json")
    check(plan["source"]==sha256(Path(__file__)) and plan["digest"]==digest(plan["rows"])
          and plan["parent"]==sha256(parent()/"delta/manifest.json"),"invalid delta")
    out=[]
    for a in plan["rows"]:
        f=dest/(a["id"]+".npy")
        check(a["sha256"]==sha256(f),"delta changed")
        out.append((a["id"],np.load(f,allow_pickle=False),parts(a["parts"]),a["forms"],"real",a["key"]))
    check(len(out)==plan["groups"]==len(set(a["group"] for a in plan["rows"])),"group coverage")
    return out


def verify():
    rows=load_delta()
    for (m,q,_),r in zip(screen(),rows,strict=True):
        check(m["id"]==r[0] and np.array_equal(q,r[1]),"delta source mismatch")
    print("DONOR_REPLAY_OK",len(rows))


if __name__=="__main__":
    import sys
    {"inventory":inventory,"freeze":freeze,"verify":verify}[sys.argv[1]]()
