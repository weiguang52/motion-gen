"""Memory-bounded, frame-independent mesh decode; never chunks motion sampling."""

def install_mesh_batching(body_model,max_frames):
    import torch
    if max_frames<0:raise ValueError('Mesh batch frames must be nonnegative')
    if not max_frames:return
    original=body_model.forward
    def forward(params,*args,**kwargs):
        reference=params['rot6d'] if 'rot6d' in params else params['poses']
        frames=reference.shape[0]
        if frames<=max_frames:return original(params,*args,**kwargs)
        pieces=[]
        for begin in range(0,frames,max_frames):
            subset={k:(v[begin:begin+max_frames] if torch.is_tensor(v) and v.ndim and v.shape[0]==frames else v) for k,v in params.items()}
            pieces.append(original(subset,*args,**kwargs))
        return {key:torch.cat([part[key] for part in pieces],dim=0) for key in pieces[0]}
    body_model.forward=forward
