"""Predeclared kinematic proxies, distinct from manual scores. Y up, metres, 30 Hz."""
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from round1.codec import check

def smooth(x):return gaussian_filter1d(x.astype(np.float64),1.45,axis=0,mode='nearest')
def runs(mask):
    diff=np.diff(np.r_[0,np.asarray(mask,dtype=int),0])
    return list(zip(np.where(diff==1)[0],np.where(diff==-1)[0]))
def span(mask):
    return max([0]+[b-a for a,b in runs(mask)])
def range90(x):
    return np.percentile(x,95,axis=0)-np.percentile(x,5,axis=0)
def norm(x):return np.linalg.norm(x,axis=-1)
def geodesic(a,b):
    return np.degrees(np.arccos(np.clip(((a.astype(float)*b).sum(axis=(-1,-2))-1.)/2,-1.,1.)))
def wrap(x):return (x+180.)%360.-180.
def yaw(r):return np.degrees(np.arctan2(r[:,0,0,2],r[:,0,2,2]))

def posture(j):
    y=j[:,0,1]
    feet=j[:,[7,8,10,11],1].min(1)
    dh=y-feet
    reach=norm((j[:,[7,8]]-j[:,0,None])[:,:,[0,2]]).max(1)
    ht=j[:,15,1]-y
    knee=j[:,[4,5],1].min(1)-y
    # Both FK geometry and absolute world height matter, so floating seated poses fail.
    low=((y>=-.05)&(y<=.31)&(dh>-.08)&(dh<.27)&(ht>.265)&(knee>-.18)&(reach>.30)
         &(feet>=-.115)&(feet<=.163))
    high=((y>=.68)&(y<1.16)&(dh>=.65)&(ht>.32)&(knee<-.26)&(feet>=-.115)&(feet<=.163))
    return low,high,feet,dh

def returned(x,min_range):
    if range90(x)<min_range:return False
    # A real reversal rather than a constant offset, or monotonic head turn.
    for s in (x,-x):
        if len(find_peaks(s,prominence=.37*min_range,distance=6)[0]):return True
    return False

def expression(j,r,action):
    """Head = neck @ head, wrist labels use anatomical side, not screen coordinates."""
    if len(j)<18:return False
    chest=r[:,0]@r[:,3]@r[:,6]@r[:,9]
    if action in ('nod','shake'):
        q=r[:,12]@r[:,15]
        angle=smooth(np.degrees(Rotation.from_matrix(q@q[0].T).as_rotvec()))
        pitch,turn=angle[:,0],angle[:,1]
        a,b=range90(pitch),range90(turn)
        if action=='nod':
            body_pitch=range90(np.degrees(np.arcsin(np.clip(chest[:,1,2],-1,1))))
            return bool(returned(pitch,5.) and a>=1.10*b and body_pitch<max(22.,1.8*a))
        return bool(returned(turn,10.) and b>=1.10*a)
    # Row vectors times the chest basis yield local XYZ. Positive X is anatomical left.
    p=smooth((j-j[:,9:10])@chest)
    hand=p[:,20:22]
    shoulder=p[:,16:18]
    elbow=p[:,18:20]
    arm=hand-shoulder
    side=arm[:,:,0]*np.array([1.,-1.])
    height=arm[:,:,1]
    if action.startswith('wave_'):
        i=int(action.endswith('_r'))
        lifted=(height[:,i]>-.075)&(hand[:,i,1]-elbow[:,i,1]>.045)
        for a,b in runs(lifted):
            if b-a<15:continue
            tx=arm[a:b,i,0]
            # At least two opposite extrema, not just raising an arm or turning the torso.
            if range90(tx)>=.105 and all(len(find_peaks(s,distance=5,prominence=.045)[0]) for s in (tx,-tx)):
                return True
        return False
    if action.startswith('point_'):
        i=int(action.endswith('_r'))
        if norm(range90(arm[:,i]))<.085:return False
        ok=(side[:,i]>.275)&(norm(arm[:,i])>.385)&(height[:,i]>-.205)&(height[:,i]<.32)
        return span(ok&(side[:,i]-side[:,1-i]>.11))>=9
    if action=='open':
        return bool(norm(range90(arm)).min()>.075 and span((side>.275).all(1)&(height>-.225).all(1))>=9)
    if action=='arms':
        crossed=(hand[:,0,0]<.035)&(hand[:,1,0]>-.035)&(hand[:,0,0]<hand[:,1,0]+.025)
        chest_high=(height>-.245).all(1)&(height<.10).all(1)
        return bool(norm(range90(arm)).min()>.055 and span(crossed&chest_high&(norm(arm)<.445).all(1))>=10)
    if action=='clap':
        dist=norm(hand[:,0]-hand[:,1])
        for k in find_peaks(-dist,prominence=.075,distance=5)[0]:
            if dist[k]<.205 and height[k].mean()>-.31:return True
        return False
    if action=='shrug':
        a=shoulder[:,:,1]
        return bool((range90(a)>.016).all() and returned(a.mean(1),.018)
                    and np.corrcoef(a.T)[0,1]>.40)
    raise ValueError(action)

def daily(j,r,key,low,high,feet):
    a=smooth(j)
    if key=='walk':
        shift=a[-6:,0].mean(0)-a[:6,0].mean(0)
        f=r[0,0,:,2]
        legs=a[:,7]-a[:,8]
        return bool(shift[[0,2]]@f[[0,2]]>.36 and range90(legs@f)>.28 and high.mean()>.52)
    if key=='jump':
        return bool(span(feet>.135)>=3 and np.ptp(a[:,0,1])>.12 and high[-12:].mean()>.5)
    if key in ('left','right'):
        # +Y turns the canonical +Z forward axis toward anatomical +X (left).
        turn=np.degrees(np.unwrap(np.radians(yaw(r))))
        delta=np.median(turn[-8:])-np.median(turn[:6])
        return bool((delta if key=='left' else -delta)>=42 and high.mean()>.52)
    if key=='sit':
        return bool(high[:12].mean()>.55 and low[-15:].mean()>=.8 and span(low)>=12)
    if key=='bow':
        t=r[:,0]@r[:,3]@r[:,6]@r[:,9]
        angle=smooth(np.degrees(np.arcsin(np.clip(-t[:,1,2],-1,1))))
        return bool(returned(angle,22.) and np.max(angle)>24. and high[-12:].mean()>.5)
    return expression(j,r,key)

def measure(c,r):
    h=20 if r['prefix_id'] else 0
    j0=c['joints'].astype(float)
    q0=c['pose_mats'].astype(float)
    j,q=j0[h:],q0[h:]
    check(len(j)==r['future_frames'] and np.isfinite(j0).all(),'wrong decoded motion')
    low,high,feet,dh=posture(j)
    key=r['action']
    kind=r['condition']
    hist=max(0,h-1)
    angle=yaw(q0[hist:])
    av=geodesic(q0[hist+1:],q0[hist:-1])*30
    speed=norm(np.diff(j0[hist:],axis=0))*30
    err=norm(c['position_residual'][h:])*1000
    vx=norm(np.diff(j[:,0],axis=0))*30
    mean_foot=feet.mean()
    retention=bool(low.mean()>=.90 and low[-12:].mean()>=.80 and span(high)<5)
    result=dict(low_ratio=float(low.mean()),low_seconds=float(low.sum()/30.),floor=retention,
                floor_tail=bool(low[-15:].mean()>=.8),high_tail=bool(high[-15:].mean()>=.8),
                terminal_hip_m=float(np.median(j[-15:,0,1])),foot_mean_m=float(mean_foot),
                bad_ground=float(((feet<-.10)|(feet>.16)).mean()),root_speed95=float(np.percentile(vx,95)),
                angular_p95=float(np.percentile(av,95)),angular_peak=float(av.max()),
                yaw_deg=float(abs(wrap(np.median(np.degrees(np.unwrap(np.radians(angle)))[-6:])-angle[0]))),
                yaw_max_deg=float(abs(wrap(angle-angle[0])).max()),
                fk_mm=float(err.mean()),fk_p95_mm=float(np.percentile(err,95)),fk_max_mm=float(err.max()),
                joint_speed95=float(np.percentile(speed,95)))
    if h:
        seam=av[:3]
        distance=norm(j0[h]-j0[h-1])
        result.update(seam_deg_s=float(seam.max()),seam_frame_deg_s=float(av[0].max()),
                      seam_joint_m=float(distance.max()),seam_root_m=float(distance[0]),
                      seam_ok=bool(seam.max()<=720 and distance.max()<=.16 and distance[0]<=.085))
    if kind=='express':
        raw=bool(expression(j,q,key))
        # Tolerate only isolated 1-2 frame classification gaps inside a stable seated interval.
        continuous=low.copy()
        for a,b in runs(~low):
            if a>0 and b<len(low) and b-a<=2:continuous[a:b]=True
        during=any(expression(j[a:b],q[a:b],key) for a,b in runs(continuous) if b-a>=18)
        result.update(action_ok=raw,during_low=bool(during),success=bool(retention and raw and during))
        if key.endswith(('_r','_l')):
            other=key[:-1]+('l' if key.endswith('_r') else 'r')
            wrong=bool(expression(j,q,other))
            result.update(side_ok=raw and not wrong,wrong_only=wrong and not raw,
                          both_sides=wrong and raw,
                          exact_side_floor=bool(result['success'] and not wrong))
            result['success']=result['exact_side_floor']
    elif kind=='hold':
        delta=norm(j-j0[h-1])
        root=float(np.percentile(delta[:,0],95))
        upper=float(np.percentile(delta[:,[15,20,21]],95))
        pose=float(np.percentile(geodesic(q,q0[h-1]),95))
        still=bool(root<.085 and upper<.16 and pose<22. and np.percentile(speed[:,[15,20,21]],95)<.75)
        result.update(still=still,success=retention and still,root_drift_m=root,upper_drift_m=upper,
                      pose_drift_deg=pose)
    elif kind=='rise':
        v=j0[h-1:,0,1]
        target=bool(result['high_tail'] and span(high)>=12 and np.median(v[-15:])-v[0]>.38)
        mid=((v>.31)&(v<.68))
        # Separately flag an endpoint without a plausible transfer of support.
        first=np.where(high)[0]
        middle=span(mid[:first[0]+1]) if len(first) else 0
        ramp=bool(middle>=4 and np.max(abs(np.diff(v)))<.105 and result['seam_ok'])
        result.update(success=target,transfer=target and ramp,middle_frames=middle,
                      immediate=bool(high[:3].any()))
    else:
        result['success']=bool(daily(j,q,key,low,high,feet))
    if h:
        result['continuous_success']=bool(result['success'] and result['seam_ok']
                                      and (kind!='rise' or result['transfer']))
    return result
