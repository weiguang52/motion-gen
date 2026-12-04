"""HY native column-interleaved 6D rotations and fixed SMPL-H-order FK."""
import numpy as np

PARENTS=np.array([-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19])


def rot6d_to_matrix(rot6d):
    data=np.asarray(rot6d,dtype=np.float64)
    if data.shape[-1]!=6 or not np.isfinite(data).all():raise ValueError('Invalid HY rotation 6D')
    # HY uses flattened first TWO COLUMNS interleaved, unlike DART row-6D.
    pair=data.reshape(*data.shape[:-1],3,2);a,b=pair[...,0],pair[...,1]
    norm=np.linalg.norm(a,axis=-1,keepdims=True)
    if np.any(norm<1e-8):raise ValueError('Degenerate HY rotation first axis')
    x=a/norm;b=b-np.sum(x*b,axis=-1,keepdims=True)*x
    norm=np.linalg.norm(b,axis=-1,keepdims=True)
    if np.any(norm<1e-8):raise ValueError('Degenerate HY rotation second axis')
    y=b/norm;z=np.cross(x,y)
    return np.stack([x,y,z],axis=-1).astype(np.float32)


def forward_kinematics(local,rest,parents,translation):
    local=np.asarray(local,dtype=np.float32);rest=np.asarray(rest,dtype=np.float32);parents=np.asarray(parents,dtype=int);translation=np.asarray(translation,dtype=np.float32)
    if local.ndim!=4 or local.shape[1:]!=(22,3,3) or rest.shape!=(22,3) or not np.array_equal(parents,PARENTS):raise ValueError('Expected standard 22-body skeleton')
    if translation.shape!=(len(local),3):raise ValueError('Translation frame mismatch')
    if not all(np.isfinite(x).all() for x in (local,rest,translation)):raise ValueError('Nonfinite FK input')
    xyz=np.zeros((len(local),22,3),dtype=np.float32);world=np.zeros_like(local)
    for joint,parent in enumerate(parents):
        if parent<0:world[:,joint]=local[:,joint];xyz[:,joint]=rest[joint]+translation
        else:
            world[:,joint]=world[:,parent]@local[:,joint]
            xyz[:,joint]=xyz[:,parent]+np.einsum('tij,j->ti',world[:,parent],rest[joint]-rest[parent])
    return xyz,world


def export_chunk(rot6d,translation,rest,parents,text,meta,as_arrays=False,precomputed_geometry=None):
    if precomputed_geometry is None:rotations=rot6d_to_matrix(rot6d)
    else:
        if not np.array_equal(np.asarray(parents)[:22],PARENTS):raise ValueError("Invalid precomputed skeleton")
        if np.asarray(translation).shape!=(len(rot6d),3) or not np.isfinite(translation).all():raise ValueError("Invalid precomputed translation")
        rotations=np.asarray(precomputed_geometry[0],dtype=np.float32)
    if rotations.ndim!=4 or rotations.shape[1] not in (22,52):raise ValueError('Expected [T,22/52,6] native rotations')
    local=rotations[:,:22]
    if precomputed_geometry is None:xyz,_=forward_kinematics(local,rest[:22],parents[:22],translation)
    else:
        xyz=np.asarray(precomputed_geometry[1],dtype=np.float32)
        if local.shape!=(len(rot6d),22,3,3) or xyz.shape!=(len(rot6d),22,3) or not np.isfinite(xyz).all() or not np.isfinite(local).all():raise ValueError("Invalid precomputed GPU geometry")
    n=len(xyz);root=local[:,0].copy();local=local.copy();local[:,0]=np.eye(3)
    yaw=np.unwrap(np.arctan2(root[:,0,2],root[:,2,2]))
    arr=lambda x:np.asarray(x) if as_arrays else np.asarray(x).tolist()
    return dict(backend='hymotion_lite',variant='HY-Motion-1.0-Lite',fps=30,segment_index=0,num_segments=1,segment_frames=n,segment_seconds=n/30,frames=n,seconds=n/30,text=text,motion=arr(xyz.transpose(1,2,0)),local_rot_mats=arr(local),head_rot_mats=arr(local[:,15]),left_wrist_rot_mats=arr(local[:,20]),right_wrist_rot_mats=arr(local[:,21]),global_orient=arr(root),transl=arr(translation),robot=dict(root_pos=arr(xyz[:,0]),root_rot_ang=arr(-yaw/2),root_yaw=arr(yaw),next_root_rot_ang=float(-yaw[-1]/2)),coordinate_system='right-handed Y-up metres; official fixed SMPL-H-order rig; native parent-local rotation basis; root identity in local_rot_mats',streaming_mode='whole_sequence',continuation_supported=False,meta=meta,done=True)

EXTERNAL_RIG_BUFFERS=frozenset('body_model.'+name for name in ('v_template','j_template','skin_weights','skin_indices','parents'))


def validate_checkpoint_keys(missing,unexpected):
    if set(missing)-EXTERNAL_RIG_BUFFERS or unexpected:
        raise RuntimeError('Checkpoint/config mismatch: missing='+str(missing)+' unexpected='+str(unexpected))
