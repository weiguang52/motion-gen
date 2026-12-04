"""Private HY decode adapter: exact mesh minimum-Y semantics, no full vertex XYZ.

Only install in the service pipeline, whose consumer uses vertices[...,1].amin().
The one-point 'vertices' buffer is a floor reduction, NOT an exported mesh.
"""
import torch
import torch.nn.functional as F


def floor_and_joints(rot,body,parents):
    n,j=rot.shape[:2];rest=body.j_template
    rel=rest.clone();rel[1:]=rest[1:]-rest[body.parents[1:]]
    mats=torch.zeros(n,j,4,4,device=rot.device,dtype=rot.dtype)
    mats[...,:3,:3]=rot;mats[...,:3,3]=rel;mats[...,3,3]=1
    chain=[mats[:,0]]
    for i in range(1,j):chain.append(torch.bmm(chain[parents[i]],mats[:,i]))
    world=torch.stack(chain,dim=1);joints=world[...,:3,3].clone()
    rest_h=F.pad(rest,[0,1],value=0)
    transformed=torch.einsum('bjcd,jd->bjc',world[...,:3,:],rest_h)
    # Only row Y is required for skinned vertex minimum. Same rest subtraction,
    # weights, 4 influences and sum order as upstream full 4x4 LBS.
    yrows=world[:,:,1,:].clone();yrows[:,:,3]=world[:,:,1,3]-transformed[:,:,1]
    gathered=torch.stack([yrows[:,body.skin_indices[:,k].long()] for k in range(4)],dim=2)
    weighted=(gathered*body.skin_weights[None,:,:,None]).sum(dim=2)
    vh=F.pad(body.v_template,[0,1],value=1)
    y=torch.einsum('bvd,vd->bv',weighted,vh)
    return y,joints


def install_floor_minimum(body,max_frames=120,converter=None):
    if converter is None:
        from hymotion.utils.geometry import rot6d_to_rotation_matrix
        converter=rot6d_to_rotation_matrix
    if max_frames<1:raise ValueError('floor batch must be positive')
    parents=body.parents.detach().cpu().tolist();original=body.forward
    def forward(params):
        if 'rot6d' not in params:raise ValueError('Floor adapter requires native rot6d')
        six=params['rot6d'];floors=[];joints=[]
        for start in range(0,len(six),max_frames):
            rot=converter(six[start:start+max_frames])
            if rot.shape[1]==22:
                eye=torch.eye(3,device=rot.device,dtype=rot.dtype)[None,None].expand(len(rot),30,3,3)
                rot=torch.cat([rot,eye],dim=1)
            if rot.shape[1]!=len(parents):raise ValueError('Unexpected body joint count')
            y,xyz=floor_and_joints(rot,body,parents)
            # Preserve float32 addition before reduction, as in full mesh path.
            if 'trans' in params:y=y+params['trans'][start:start+max_frames,1,None]
            floors.append(y.amin(dim=1));joints.append(xyz)
        floor=torch.cat(floors);marker=torch.zeros(len(six),1,3,device=six.device,dtype=floor.dtype)
        marker[:,0,1]=floor
        return dict(vertices=marker,keypoints3d=torch.cat(joints),floor_reduction_only=True)
    body.forward=forward
    return original
