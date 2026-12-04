"""Conservative unilateral-hand geometry checks. Not a semantic motion classifier."""
import re
import numpy as np


def expected_hand(text):
    text = text.lower()
    if re.search(r'\b(both|left)\b', text) and re.search(r'\b(right|both)\b', text):
        return None
    if re.search(r"\b(not|never|without)\b|\bdon.t\b", text):
        return None
    right = bool(re.search(r'\bright\s+(hand|arm)\b', text))
    left = bool(re.search(r'\bleft\s+(hand|arm)\b', text))
    return 'right' if right and not re.search(r'\bleft\b', text) else ('left' if left and not re.search(r'\bright\b', text) else None)


def hand_features(xyz, fps):
    """[T,22,3] Y-up XYZ; translation/yaw invariant wrist-to-shoulder features."""
    xyz = np.asarray(xyz, dtype=np.float64)
    if xyz.ndim != 3 or xyz.shape[1:] != (22,3) or not np.isfinite(xyz).all():
        raise ValueError('Expected finite [T,22,3] XYZ')
    if not len(xyz) or fps <= 0:
        raise ValueError('Empty clip or invalid fps')
    # Torso frame removes root translation, yaw, and shared torso rotation.
    up = xyz[:,9]-xyz[:,0]
    up /= np.maximum(np.linalg.norm(up,axis=1,keepdims=True),1e-8)
    across = xyz[:,2]-xyz[:,1]
    forward = np.cross(across,up)
    forward /= np.maximum(np.linalg.norm(forward,axis=1,keepdims=True),1e-8)
    across = np.cross(up,forward)
    basis = np.stack([across,up,forward],axis=-1)
    features={}
    for side, shoulder, elbow, wrist in [('left',16,18,20),('right',17,19,21)]:
        relative = np.einsum('ti,tij->tj',xyz[:,wrist]-xyz[:,shoulder],basis)
        length = float(np.mean(np.linalg.norm(xyz[:,elbow]-xyz[:,shoulder],axis=1)+np.linalg.norm(xyz[:,wrist]-xyz[:,elbow],axis=1)))
        length = max(length,.1)
        travel = float(np.linalg.norm(np.diff(relative,axis=0),axis=1).sum())
        duration = max((len(xyz)-1)/fps,1/fps)
        height = relative[:,1]
        features[side] = dict(mean_height=float(height.mean()),max_height=float(height.max()),height_range=float(np.ptp(height)),travel=travel,speed=travel/duration,arm_length=length,score=float((height.mean()+.5*np.ptp(height)+.15*travel/duration)/length))
    return features


def assess_hand(xyz, fps, expected, margin=.12):
    f=hand_features(xyz,fps)
    other='left' if expected=='right' else 'right'
    dominance=f[expected]['score']-f[other]['score']
    # Only reject clear opposite-side dominance; ambiguity is not success.
    return dict(expected=expected,dominance=float(dominance),reversed=bool(dominance < -margin),ambiguous=bool(abs(dominance)<=margin),features=f)


def choose_candidate(sample, assess, retries):
    """sample(attempt) is read-only w.r.t. session; caller commits chosen value once."""
    candidates=[]
    for attempt in range(retries+1):
        value=sample(attempt)
        diagnosis=assess(value)
        candidates.append((value,diagnosis,attempt))
        if not diagnosis['reversed']:
            return value,dict(diagnosis, retries_used=attempt, selected_attempt=attempt, fallback=False, candidate_dominance=[x[1]['dominance'] for x in candidates])
    value,diagnosis,attempt=max(candidates,key=lambda x:x[1]['dominance'])
    return value,dict(diagnosis,retries_used=retries,selected_attempt=attempt,fallback=True,candidate_dominance=[x[1]['dominance'] for x in candidates])
