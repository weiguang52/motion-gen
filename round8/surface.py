"""Independent full LBS audit of captured HTTP outputs, after GPU post and serialization."""
import argparse
from pathlib import Path

import numpy as np
import torch

from round1.codec import check, sha256, read_npz, PARENTS
from round3.protocol import load_json, write
from round4.baselines import PROTOCOL
from round5.clean import digest
from round6.plane import rot, Plane, geometry
from .fingers import Fingers,geometry as hands
from .data import root
from round7.sole import template, Sole
from round7.surface import groups,totals,folder as control


def folder(role,tag,trial="http"):
    if not role.startswith("r8_"):
        return control(role,tag)
    return root()/trial/role/tag


def measure(model, sole, x, mask, plane, fingers):
    curves, gaps, palmgaps = [], [], []
    for u in x.split(64):
        data = model(dict(rot6d=u[:,3:135].reshape(-1,22,6),trans=u[:,:3]))
        y = data["vertices"][:,:,1]
        check(y.shape==(len(u),24256),"mesh resolution")
        lows = torch.stack([y.amin(-1),y[:,mask[0]].amin(-1),y[:,mask[1]].amin(-1)],-1)
        s = sole.measure(rot(u[None]),u[None,:,1]+model.j_template[0,1]-sole.rest[0,1])[0]
        gaps.append((s.amin(-1)-lows[:,2]).abs().amax())
        h = fingers.measure(rot(u[None]),u[None,:,1]+model.j_template[0,1]-plane.rest[0,1],plane)[0][0]
        palmgaps.append((h.amin(-1)-lows[:,1]).abs().amax())
        curves.append(lows)
    return torch.cat(curves), torch.stack(gaps).amax(),torch.stack(palmgaps).amax()


def validate(role,tag,rows,model,sole,mask,dest,trial,plane,fingers):
    directory = folder(role,tag,trial)
    path = directory/"serialized.json"
    meta = load_json(path)
    check(meta["variant"]==role and meta["protocol"]==PROTOCOL and
          meta.get("eval_set",digest(rows))==digest(rows) and
          set(meta["sha256"])=={r["case_id"] for r in rows},"incomplete roster")
    stats, curves = {}, {}
    error, full_error, hand_error = 0.,0.,0.
    for start in range(0,len(rows),12):
        block = rows[start:start+12]
        motions = []
        for r in block:
            cid = r["case_id"]
            f = directory/"motions"/(cid+".npz")
            check(sha256(f)==meta["sha256"][cid],"captured motion integrity")
            z = read_npz(f)
            check(np.array_equal(z["rest"],model.j_template[:22].cpu().numpy()),"display rig")
            motions.append(z["native"])
        data = torch.as_tensor(np.concatenate(motions),device=model.j_template.device,dtype=torch.float32)
        y,gap,palm = measure(model,sole,data,mask,plane,fingers)
        hand_error = max(hand_error,float(palm))
        error = max(error,float(gap))
        split = np.cumsum([len(x) for x in motions])[:-1]
        for r,lows in zip(block,np.split(y.cpu().numpy(),split)):
            cid = r["case_id"]
            check(len(lows)==r["future_frames"] and np.isfinite(lows).all(),"non-finite height")
            full_error = max(full_error,abs(float(lows[:,0].min())-meta["mesh"][cid]["future_mesh_min_m"]))
            d = dict(n=len(lows),kind=r.get("condition",r["action"]),
                     floating=int((lows[:,2]>.08).sum()),deep_after_entry=int((lows[6:,2]<-.01).sum()))
            for i,k in enumerate(("all","hands","feet")):
                d[k+"_min"] = float(lows[:,i].min())
                for j in (0,1,5):
                    d[k+str(j)] = int((lows[:,i]<-j/100.).sum())
            stats[cid]=d
            curves[cid]=lows
        if start%120==0:
            print("LBS",role,tag,start,len(rows),error,full_error,flush=True)
    check(hand_error<2e-5 and error<2e-5 and full_error<2e-5,"full mesh mismatch")
    table = {k:totals([v for v in stats.values() if k=="all" or v["kind"]==k])
             for k in sorted({"all"}|{v["kind"] for v in stats.values()})}
    f = dest/(tag+".npz")
    with f.open("xb") as fp:
        np.savez(fp,**curves)
    report = dict(variant=role,tag=tag,source=sha256(path),vertices=24256,foot_vertices=2892,
                  hand_vertices=4598,hand_error_m=hand_error,foot_error_m=error,global_error_m=full_error,stats=table,sha256=sha256(f),cases=stats)
    write(dest/(tag+".json"),report)
    print("MESH",role,tag,table["all"],flush=True)


@torch.inference_mode()
def run(role, trial, device):
    from hymotion.pipeline.body_model import WoodenMesh
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    model = WoodenMesh().eval().to(device)
    check(np.array_equal(model.parents.cpu().numpy()[:22],PARENTS),"parent chain")
    owner = model.skin_indices.gather(1,model.skin_weights.argmax(1,keepdim=True)).flatten()
    mask = (torch.where(owner>=20)[0],torch.where((owner==7)|(owner==8)|(owner==10)|(owner==11))[0])
    check([len(x) for x in mask]==[4598,2892],"changed surface")
    sole = Sole(template()).eval().to(device)
    check(role in ("r8_20261213","r8_20261214") and trial.isidentifier(),"invalid destination")
    dest = root()/trial/role/"surface"
    dest.mkdir(exist_ok=True)
    plane = Plane(*geometry()).eval().to(device)
    fingers = Fingers(hands()).eval().to(device)
    for tag,rows in groups().items():
        if (dest/(tag+".json")).exists():
            m = load_json(dest/(tag+".json"))
            check(m["source"]==sha256(folder(role,tag,trial)/"serialized.json") and
                  m["sha256"]==sha256(dest/(tag+".npz")), "stale audit")
            continue
        validate(role,tag,rows,model,sole,mask,dest,trial,plane,fingers)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("role")
    p.add_argument("--trial",default="http")
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    a=p.parse_args()
    run(a.role,a.trial,a.device)
