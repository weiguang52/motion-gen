"""Score the returned sequence in observation coordinates. Keep both FK rigs separate."""
import numpy as np

from round1.codec import check, decode201
from round3.metrics import (posture, span, norm, expression, yaw, wrap, geodesic)
from round4.evidence import score
from .protocol import proximity, cadence


def evaluate(x, r, rig, category):
    key = r["action"]
    label = dict(r)
    extra = category == "novel"
    if extra:
        label["condition"] = "hold"  # Provides seam, pose and foot diagnostics only.
    elif category == "turns":
        label["condition"] = "rise" if key=="rise" else "express"
    item = score(x,label,rig)
    c = decode201(x,rig)
    j = c["joints"][20:].astype(float)
    q = c["pose_mats"][20:].astype(float)
    low,high,feet,_ = posture(j)
    if extra:
        hit = proximity(j,q,key)
        item.update(action_ok=hit,success=hit and item["floor"],
                    continuous_success=hit and item["floor"] and item["seam_ok"])
        for k in ("still","pose_drift_deg","upper_drift_m"):
            del item[k]
    if r.get("standing"):
        check(key=="wave_r","unplanned standing action")
        retained = bool(high.mean()>=.9 and high[-12:].mean()>=.8 and span(low)<5)
        ok = retained and item["side_ok"]
        item.update(stand=retained,success=ok,continuous_success=ok and item["seam_ok"])
    if key=="clap":
        item["clap"] = cadence(j,q)
    if label["condition"]=="rise":
        ids = np.flatnonzero(np.convolve(high.astype(int),np.ones(12,dtype=int),"valid")==12)
        item["standing_s"] = float(ids[0]/30.) if len(ids) else None
    pts = c["joints"][18:].astype(float)
    step = np.diff(pts,axis=0)
    item["jump_m_s"] = float(norm(step[1]-step[0]).max()*30.)
    item["wrist_min_m"] = float(j[:,20:,1].min())
    item["wrist_low_frames"] = int((j[:,20:,1].min(-1)<-.05).sum())
    item["xz_max_m"] = float(norm((pts[2:,0]-pts[1,0])[:,[0,2]]).max())
    item["xz_end_m"] = float(norm((pts[-1,0]-pts[1,0])[[0,2]]))
    item["height_delta_m"] = float(pts[-1,0,1]-pts[1,0,1])
    return item
