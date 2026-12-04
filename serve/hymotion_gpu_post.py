"""Opt-in GPU Markley smoothing + SciPy-equivalent Savitzky-Golay interpolation."""
import torch

def smooth_rotations(six,sigma=1.):
    from hymotion.utils.geometry import rot6d_to_rotation_matrix,matrix_to_quaternion,quaternion_to_matrix,rotation_matrix_to_rot6d,gaussian_kernel1d
    if sigma!=1.:raise ValueError('Only calibrated sigma1 supported')
    q=matrix_to_quaternion(rot6d_to_rotation_matrix(six)).float()
    B,T,J,_=q.shape
    weights=gaussian_kernel1d(sigma=1.,order=0,radius=4)[::-1].copy()
    ids=(torch.arange(T,device=q.device)[:,None]+torch.arange(-4,5,device=q.device)[None]).clamp(0,T-1)
    windows=q[:,ids] # B,T,9,J,4; antipodal flips cancel in outer product
    accumulator=torch.zeros((B,T,J,4,4),device=q.device,dtype=torch.float64)
    for k,weight in enumerate(weights):
        cur=windows[:,:,k]
        accumulator+=(cur[...,None]*cur[...,None,:]*float(weight)).double()
    accumulator/=float(weights.sum())
    _,eigenvectors=torch.linalg.eigh(accumulator)
    out=eigenvectors[...,-1].float()
    return rotation_matrix_to_rot6d(quaternion_to_matrix(out)).to(six)

_FILTERS={}
def smooth_translation(value,window_length=11,polyorder=5):
    if (window_length,polyorder)!=(11,5):raise ValueError('Only calibrated SG11/poly5 supported')
    from scipy.signal import savgol_filter
    import numpy as np
    batched=value.ndim==3;x=value if batched else value[None]
    n=x.shape[1];key=(n,str(value.device))
    if key not in _FILTERS:
        # This encodes mode=interp edge polynomial fits as well as the interior FIR.
        matrix=savgol_filter(np.eye(n,dtype=np.float64),11,5,axis=0)
        _FILTERS[key]=torch.tensor(matrix,device=value.device,dtype=torch.float64)
    out=(_FILTERS[key]@x.double()).to(value.dtype)
    return out if batched else out[0]

def install_gpu_smoothing(pipeline):
    pipeline.smooth_with_slerp=smooth_rotations
    pipeline.smooth_with_savgol=smooth_translation

def export_geometry(six,translation,rest,parents,device):
    """Match export's float64 6D orthonormalization, then float32 22-joint FK on GPU."""
    x=torch.as_tensor(six,device=device,dtype=torch.float64).reshape(-1,22,3,2)
    a,b=x[...,0],x[...,1];a=a/torch.linalg.vector_norm(a,dim=-1,keepdim=True)
    b=b-(a*b).sum(-1,keepdim=True)*a;b=b/torch.linalg.vector_norm(b,dim=-1,keepdim=True)
    local=torch.stack((a,b,torch.linalg.cross(a,b,dim=-1)),dim=-1).float()
    offsets=torch.as_tensor(rest[:22],device=device,dtype=torch.float32)
    trans=torch.as_tensor(translation,device=device,dtype=torch.float32)
    world=[local[:,0]];xyz=[offsets[0]+trans]
    for i,parent in enumerate(parents[1:22],1):
        p=int(parent);world.append(world[p]@local[:,i])
        xyz.append(xyz[p]+(world[p]@(offsets[i]-offsets[p])[None,:,None])[...,0])
    return local.cpu().numpy(),torch.stack(xyz,dim=1).cpu().numpy()
