"""Research-only local donor delta. The versioned data, manifests and R7 models are read-only."""
from pathlib import Path
import os
import re
import numpy as np

from round1.benchmark import actor, mapping, token
from round1.codec import body, check, check_canonical, decode272, rotation_matrix, sha256
from round3.compose import PARTS, redact
from round3.protocol import DATA, PACK, load_json, write
from round5.clean import digest
from round7.data import links, root as parent
from round7.bank import parts, records as old_records

# Reviewed source crops, in the 30 Hz training coordinates. Do not use evaluation phrases.
CROPS={"004588":(0,124), "005165":(6,157), "006134":(71,164),
       "008175":(0,92), "008441":(0,106), "014539":(0,106)}
TEXT=["A person salutes by raising their right hand to their head.",
      "A person lifts the right arm in a military salute."]
SOURCE="ec740a269d202c3dac38569e456e5f1caf7f3ed745e4cd99a9fe727147fe8a25"
TEACHER="a9dd269d3b320f4738e975c501907c038c04855d8243a6f13e9625c5a4ca3623"


def root():
    u=Path(os.environ["U"]).resolve()
    check(u.parent==parent().parent and u.name.startswith("round8_"),"isolated output")
    return u


def lineage():
    old,held,prior=links()
    path=parent()/"supplement"/"manifest.json"
    check(sha256(path)==SOURCE and sha256(parent()/"teacher/manifest.json")==TEACHER,"wrong R7")
    previous=load_json(path)["rows"]
    prior.update(x["group"] for x in previous)
    rows=mapping(DATA)
    prior.update(token(r["source_group"]) for r in rows if r["split"]!="train")
    check(sha256(PACK/"rest.npy")==old["rest_sha256"],"rest mismatch")
    return held, prior, {r["id"]:r for r in rows}


def screen():
    held,prior,index=lineage()
    rest=np.load(PACK/"rest.npy",allow_pickle=False)
    selected=[]
    for idx,(a,b) in sorted(CROPS.items()):
        row=index[idx]
        g=token(row["source_group"])
        check(not {g,actor(row)} & held and g not in prior and row["split"]=="train"
              and row["mirrored"].lower()=="false" and float(row["fps"])==30.,"ineligible donor")
        prior.add(g)
        fp=DATA/row["motion_path"]
        tp=DATA/row["text_path"]
        sentences=[s.split("#")[0] for s in tp.read_text().splitlines()]
        check(any(re.search(r"\bsalut",t,re.I) for t in sentences),"no evidence")
        item=decode272(np.load(fp,allow_pickle=False),rest)
        check(0<=a<b<=len(item["joints"]) and b-a>=45,"crop")
        check(np.linalg.norm(item["position_residual"],axis=-1).mean()<.001,"FK disagreement")
        c=body(item["pose_mats"][a:b],item["transl"][a:b],rest)
        check_canonical(c)
        q=c["pose_mats"]
        xyz=c["joints"]
        basis=q[:,0]@q[:,3]@q[:,6]@q[:,9]
        local=(xyz-xyz[:,15:16])@basis
        wrist=local[:,21]
        approach=(np.linalg.norm(wrist,axis=1)<.31)&(wrist[:,0]<-.02)&(wrist[:,1]>-.16)
        check(approach.sum()>=10 and np.ptp(wrist[:,1])>.25,"insufficient right-hand evidence")
        check(xyz[:,21,1].min()>.22,"low arm support")
        joints=PARTS["right_arm"]
        pose=q[:,joints]
        check(rotation_matrix(pose),"invalid SO(3)")
        data=redact(dict(joint_ids=joints,pose_mats=pose),["right_arm"])["hy"][:,75:135]
        mask=parts(["right_arm"])
        check(not data[:,~mask.repeat(6).astype(bool)].any(),"unmasked channels")
        meta=dict(id="delta_"+idx,source_id=idx,group=g,actor=actor(row),segment=[a,b],fps=30,
                  split="train",scope="noncommercial_research/local_only",source="AMASS/272v2",
                  support=False,parts=["right_arm"],text=TEXT,raw=sha256(fp),annotation=sha256(tp),
                  near_frames=int(approach.sum()),det=[float(f(np.linalg.det(pose))) for f in (np.min,np.max)])
        selected.append((meta,data))
    return selected


def build():
    from round3.sample import Runner
    from round4.baselines import init
    init()
    data=screen()
    net=Runner("hy",[dict(prompt=t) for t in TEXT])
    net.ad.remove()
    check(list(net.prompts)==TEXT,"caption order")
    vec=np.stack([g.reshape(-1).float().numpy() for g,_ in net.b.text])
    check(vec.shape==(len(TEXT),768) and np.isfinite(vec).all(),"embedding")
    path=root()/"delta"
    path.mkdir(exist_ok=False)
    rows=[]
    for m,x in data:
        f=path/(m["id"]+".npy")
        np.save(f,x,allow_pickle=False)
        rows.append(dict(**m,sha256=sha256(f)))
    np.save(path/"language.npy",vec,allow_pickle=False)
    write(path/"manifest.json",dict(source=sha256(Path(__file__)),parent=SOURCE,
        model=net.b.checkpoint,language=sha256(path/"language.npy"),rows=rows,digest=digest(rows),
        groups=len(rows),actors=len(set(r["actor"] for r in rows)),overlaps=0))
    print("DELTA_OK",len(rows),sha256(path/"manifest.json"))


def records():
    rows,captions,lang,meta=old_records()
    path=root()/"delta"
    lock=load_json(path/"manifest.json")
    check(lock["source"]==sha256(Path(__file__)) and lock["parent"]==SOURCE and
          lock["model"]==meta["base"] and lock["language"]==sha256(path/"language.npy")
          and lock["digest"]==digest(lock["rows"]) and lock["groups"]==len(CROPS),"changed delta")
    fresh=screen()
    check(len(fresh)==len(lock["rows"]),"donor count")
    for (info,x),r in zip(fresh,lock["rows"]):
        f=path/(info["id"]+".npy")
        check(dict(**info,sha256=sha256(f))==r and np.array_equal(np.load(f,allow_pickle=False),x),
              "donor source changed")
        rows.append((r["id"],x,parts(r["parts"]),r["text"],"real","salute_r"))
    check(not set(TEXT)&set(captions),"ambiguous captions")
    return rows,captions+TEXT,np.concatenate((lang,np.load(path/"language.npy",allow_pickle=False))),meta


if __name__=="__main__":
    build()
