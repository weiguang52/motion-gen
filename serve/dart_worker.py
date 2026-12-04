"""Isolated DART runtime. stdout is a pull-based JSON protocol, diagnostics stderr."""
import contextlib
import json
import os
import sys
import traceback
import time
if __package__:
    from .dart_hand_guard import expected_hand, assess_hand, choose_candidate
else:
    from dart_hand_guard import expected_hand, assess_hand, choose_candidate
from pathlib import Path


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


class Runtime:
    def __init__(self):
        import numpy as np
        import torch
        import yaml
        import smplx
        # Official AMASS SMPL-H assets here are NPZ, not the upstream PKL layout.
        original = smplx.build_layer
        def build(*args, **kwargs):
            if kwargs.get('model_type') == 'smplh':
                kwargs['ext'] = 'npz'
                from smplx.utils import Struct
                gender = kwargs['gender'].upper()
                asset = Path(args[0]) / 'smplh' / ('SMPLH_'+gender+'.npz')
                with np.load(asset, allow_pickle=True) as archive:
                    fields = dict(archive)
                # AMASS body-only NPZ lacks MANO PCA metadata. SMPLHLayer.forward
                # consumes full rotation matrices and never uses these PCA arrays.
                for side in ('l','r'):
                    fields.setdefault('hands_components'+side, np.eye(45))
                    fields.setdefault('hands_mean'+side, np.zeros(45))
                kwargs.update(data_struct=Struct(**fields), use_pca=False, flat_hand_mean=True)
            return original(*args, **kwargs)
        smplx.build_layer = build
        from model.mld_denoiser import DenoiserMLP, DenoiserTransformer
        from model.mld_vae import AutoMldVae
        from data_loaders.humanml.data.dataset import SinglePrimitiveDataset
        from utils.misc_util import encode_text
        from diffusion import gaussian_diffusion as gd
        from diffusion.respace import SpacedDiffusion, space_timesteps
        self.np, self.torch, self.encode = np, torch, encode_text
        torch.set_num_threads(int(os.getenv('DART_CPU_THREADS', '4')))
        self.device = os.getenv('DART_DEVICE', 'cuda:0')
        self.variant = os.getenv('DART_VARIANT', 'babel')
        if self.variant not in ('babel', 'humanml3d'):
            raise ValueError('DART_VARIANT must be babel or humanml3d')
        folder = 'mld_fps_clip_repeat_euler' if self.variant == 'babel' else 'smplh_hml3d_2_8_4'
        checkpoint = Path('mld_denoiser') / folder / 'checkpoint_300000.pt'
        class ConfigLoader(yaml.SafeLoader):
            pass
        ConfigLoader.add_constructor('tag:yaml.org,2002:python/tuple', lambda l,n: l.construct_sequence(n))
        ConfigLoader.add_constructor('tag:yaml.org,2002:python/object/apply:pathlib.PosixPath', lambda l,n: str(Path(*l.construct_sequence(n))))
        def config(path):
            return yaml.load(Path(path).read_text(), Loader=ConfigLoader)
        conf = config(checkpoint.parent / 'args_read.yaml')
        self.args = conf['denoiser_args']
        model_cls = DenoiserMLP if self.args['model_type'] == 'mlp' else DenoiserTransformer
        self.model = model_cls(**self.args['model_args']).to(self.device).eval()
        self.model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
        vae_path = Path(self.args['mvae_path'])
        vc = config(vae_path.parent / 'args_read.yaml')
        self.vae = AutoMldVae(**vc['model_args']).to(self.device).eval()
        weights = torch.load(vae_path, map_location='cpu', weights_only=True)['model_state_dict']
        weights.setdefault('latent_mean', torch.tensor(0))
        weights.setdefault('latent_std', torch.tensor(1))
        self.vae.load_state_dict(weights)
        self.vae.latent_mean = weights['latent_mean'].to(self.device)
        self.vae.latent_std = weights['latent_std'].to(self.device)
        da = self.args['diffusion_args']
        self.diffusion = SpacedDiffusion(use_timesteps=space_timesteps(da['diffusion_steps'], [da['diffusion_steps']]), betas=gd.get_named_beta_schedule(da['noise_schedule'], da['diffusion_steps']), model_mean_type=gd.ModelMeanType.START_X, model_var_type=gd.ModelVarType.FIXED_SMALL if da['sigma_small'] else gd.ModelVarType.FIXED_LARGE, loss_type=gd.LossType.MSE, rescale_timesteps=False)
        data = vc['data_args']
        stand = './data/stand.pkl' if self.variant == 'babel' else './data/stand_20fps.pkl'
        self.dataset = SinglePrimitiveDataset(cfg_path=data['cfg_path'], dataset_path=data['data_dir'], sequence_path=stand, body_type=data.get('body_type', 'smplx'), batch_size=1, device=self.device, enforce_gender='male', enforce_zero_beta=1)
        self.utility = self.dataset.primitive_utility
        self.h, self.f = self.dataset.history_length, self.dataset.future_length
        self.fps = self.dataset.target_fps
        self.cfg = float(os.getenv('DART_GUIDANCE', '5'))
        if not self.np.isfinite(self.cfg) or not 0 < self.cfg <= 20:
            raise ValueError('DART_GUIDANCE must be finite and in (0,20]')
        self.guard_enabled = os.getenv('DART_HAND_GUARD', '0') == '1'
        self.guard_retries = int(os.getenv('DART_HAND_GUARD_RETRIES', '3'))
        self.guard_block = int(os.getenv('DART_HAND_GUARD_BLOCK_PRIMITIVES','1'))
        if not 1 <= self.guard_block <= 4: raise ValueError('DART hand block must be 1..4 primitives')
        self.guard_margin = float(os.getenv('DART_HAND_GUARD_MARGIN', '.12'))
        if not 0 <= self.guard_retries <= 8 or not self.np.isfinite(self.guard_margin) or self.guard_margin < 0:
            raise ValueError('Invalid DART hand guard limits')
        self.sessions = {}
        self.active = None
        self.C = torch.tensor([[1.,0,0],[0,0,1],[0,-1,0]], device=self.device)
    def fresh(self):
        t = self.torch
        batch = self.dataset.get_batch(batch_size=1)[0]
        betas = batch['betas'][:, :self.h+self.f].to(self.device)
        state = dict(history=batch['motion_tensor_normalized'].to(self.device).squeeze(2).permute(0,2,1)[:,:self.h], betas=betas, gender=batch['gender'][0], pelvis_delta=self.utility.calc_calibrate_offset({'betas':betas[:,0], 'gender':batch['gender'][0]}), transf_rotmat=t.eye(3,device=self.device)[None], transf_transl=t.zeros(1,1,3,device=self.device), yaw=None, frames=0)
        initial = self.utility.tensor_to_dict(self.dataset.denormalize(state['history']))
        initial.update(gender=state['gender'], betas=betas[:,:self.h])
        body = self.utility.feature_dict_to_smpl_dict(dict(initial, transf_rotmat=state['transf_rotmat'], transf_transl=state['transf_transl']))
        joints = self.utility.get_smpl_model(state['gender'])(betas=body['betas'].reshape(self.h,10), global_orient=body['global_orient'].reshape(self.h,3,3), body_pose=body['body_pose'].reshape(self.h,21,3,3), transl=body['transl'].reshape(self.h,3)).joints
        state['transf_transl'][:,:,2] = -joints[:,[10,11],2].min()
        return state

    def begin(self, req):
        texts = req.get('texts') or [req.get('text')]
        if not texts or any(not isinstance(x,str) or not x.strip() or len(x)>200 for x in texts):
            raise ValueError('Provide nonempty text or texts (each <=200 characters)')
        n = req.get('num_frames') or (round(req['motion_length']*self.fps) if req.get('motion_length') else len(texts)*self.f)
        if not 1 <= n <= self.fps*120:
            raise ValueError('DART request must contain 1 frame to 120 seconds')
        sid = req.get('session_id', 'default')
        if req.get('reset_session') or not req.get('continue_from_previous', True) or sid not in self.sessions:
            seed = req.get('seed') if req.get('seed') is not None else int(os.getenv('DART_SEED', '0'))
            self.torch.manual_seed(seed)
            self.sessions[sid] = self.fresh()
            self.sessions[sid]['seed'] = seed
        elif req.get('seed') is not None:
            self.torch.manual_seed(req['seed'])
            self.sessions[sid]['seed'] = req['seed']
        if len(self.sessions)>32:
            self.sessions.pop(next(iter(self.sessions)))
        embeddings = self.encode(self.dataset.clip_model, texts, force_empty_zero=True).float().to(self.device)
        self.active = dict(sid=sid, texts=texts, embeddings=embeddings, target=n, frames=0, index=0, expected=[expected_hand(x) for x in texts], guard=req.get('hand_guard') if req.get('hand_guard') is not None else self.guard_enabled, retries=req.get('hand_guard_retries') if req.get('hand_guard_retries') is not None else self.guard_retries, cfg=req.get('guidance_scale') if req.get('guidance_scale') is not None else self.cfg)
        block = req.get('hand_guard_block_primitives') or self.guard_block
        plan = []
        frame = 0
        while frame < n:
            index = min(frame//self.f, len(texts)-1)
            width = block if self.active['guard'] and self.active['expected'][index] else 1
            count = 1
            while count < width and frame+count*self.f < n:
                other = min((frame+count*self.f)//self.f, len(texts)-1)
                if texts[other] != texts[index]: break
                count += 1
            size = min(count*self.f, n-frame)
            plan.append((index,size)); frame += size
        self.active['plan'] = plan
        return dict(fps=self.fps, num_frames=n, num_segments=len(plan), backend='dart')

    def _candidate(self, s, a, n, index):
        t, u = self.torch, self.utility
        scale = t.ones(1,*self.args['model_args']['noise_shape'],device=self.device)*a['cfg']
        def guided(x, timesteps, y=None):
            yc = dict(y, uncond=False)
            yu = dict(y, uncond=True)
            conditional = self.model(x, timesteps, yc)
            uncond = self.model(x, timesteps, yu)
            return uncond + y['scale']*(conditional-uncond)
        y = dict(text_embedding=a['embeddings'][index:index+1],history_motion_normalized=s['history'],scale=scale)
        latent = self.diffusion.p_sample_loop(guided, (1,*self.args['model_args']['noise_shape']), clip_denoised=False, model_kwargs={'y':y}, progress=False, device=self.device)
        future = self.dataset.denormalize(self.vae.decode(latent.permute(1,0,2), s['history'], nfuture=self.f, scale_latent=self.args['rescale_latent']))[:,:n]
        all_frames = t.cat([self.dataset.denormalize(s['history']), future],1)
        def feature(frames):
            fd = u.tensor_to_dict(frames)
            fd.update({k:s[k] for k in ('gender','pelvis_delta','transf_rotmat','transf_transl')})
            fd['betas'] = s['betas'][:,:frames.shape[1]]
            return fd
        world = u.transform_primitive_to_world(u.feature_dict_to_smpl_dict(feature(future)))
        # FK joints are used for export; predicted features only seed the next primitive.
        joints = u.get_smpl_model(s['gender'])(betas=world['betas'].reshape(n,10), global_orient=world['global_orient'].reshape(n,3,3), body_pose=world['body_pose'].reshape(n,21,3,3), transl=world['transl'].reshape(n,3)).joints[:,:22].reshape(1,n,22,3)
        xyz = t.einsum('ij,btkj->btki', self.C, joints)[0]
        root = t.einsum('ij,btj->bti', self.C, world['transl'])[0]
        rot = self.C @ world['global_orient'][0]
        local = t.cat([t.eye(3,device=self.device).expand(n,1,3,3),world['body_pose'][0]],1)
        return dict(xyz=xyz, root=root, rot=rot, local=local, all_frames=all_frames)

    def _advance(self, state, candidate):
        u = self.utility
        frames = candidate['all_frames'][:,-self.h:]
        fd = u.tensor_to_dict(frames)
        fd.update({k:state[k] for k in ('gender','pelvis_delta','transf_rotmat','transf_transl')})
        fd['betas'] = state['betas'][:,:self.h]
        canonical, blended = u.get_blended_feature(fd, use_predicted_joints=0)
        state['history'] = self.dataset.normalize(u.dict_to_tensor(blended))
        state['transf_rotmat'],state['transf_transl'] = canonical['transf_rotmat'],canonical['transf_transl']

    def _draw_block(self, state, active, frames, index):
        # All intermediate histories are private; rejected blocks are discarded.
        temporary = {k:(v.clone() if self.torch.is_tensor(v) else v) for k,v in state.items()}
        pieces=[]
        while frames:
            size=min(self.f,frames)
            part=self._candidate(temporary,active,size,index)
            self._advance(temporary,part)
            pieces.append(part);frames-=size
        result={k:self.torch.cat([part[k] for part in pieces],dim=0) for k in ('xyz','root','rot','local')}
        result['final_state']=temporary
        return result

    def step(self):
        t, u = self.torch, self.utility
        a = self.active
        if a is None or a['frames'] >= a['target']:
            raise ValueError('No pending primitive')
        s = self.sessions[a['sid']]
        index, n = a['plan'][a['index']]
        expected = a['expected'][index] if a['guard'] else None
        started = time.perf_counter()
        seeds = []
        def draw(attempt):
            if attempt == 0:
                seeds.append(s['seed'])
                return self._draw_block(s, a, n, index)
            # Extra draws do not consume the baseline RNG stream or alter history.
            seed = (s['seed'] + 1000003*(s['frames']+1) + 9176*attempt) % (2**31-1)
            seeds.append(seed)
            devices = [t.device(self.device).index or 0] if t.device(self.device).type == 'cuda' else []
            with t.random.fork_rng(devices=devices):
                t.manual_seed(seed)
                return self._draw_block(s, a, n, index)
        if expected:
            chosen, meta = choose_candidate(draw, lambda c: assess_hand(c['xyz'].detach().cpu().numpy(), self.fps, expected, self.guard_margin), a['retries'])
        else:
            chosen=draw(0)
            meta=dict(expected=None,retries_used=0,selected_attempt=0,fallback=False)
        meta.update(hand_guard_enabled=bool(a['guard']), hand_guard_triggered=bool(meta['retries_used']), final_seed=seeds[meta['selected_attempt']], seed_scope='request_rng_stream' if meta['selected_attempt']==0 else 'primitive_retry', candidate_seeds=seeds, guidance_scale=a['cfg'])
        xyz, root, rot, local = [chosen[k] for k in ('xyz','root','rot','local')]
        yaw = self.np.unwrap(self.np.arctan2(rot[:,0,2].cpu().numpy(), rot[:,2,2].cpu().numpy()))
        if s['yaw'] is not None:
            yaw += self.np.round((s['yaw']-yaw[0])/(2*self.np.pi))*2*self.np.pi
        for key in ('history','transf_rotmat','transf_transl'):
            s[key] = chosen['final_state'][key]
        s['yaw'] = float(yaw[-1])
        start_frame = s['frames']
        s['frames'] += n
        a['frames'] += n
        a['index'] += 1
        meta['worker_elapsed_s'] = time.perf_counter()-started
        if expected: print('HAND_GUARD '+json.dumps(meta), file=sys.stderr, flush=True)
        array = lambda x:x.detach().cpu().numpy().tolist()
        return dict(meta=meta, backend='dart', variant=self.variant, fps=self.fps, segment_index=a['index']-1, num_segments=len(a['plan']), segment_frames=n, segment_seconds=n/self.fps, frames=a['frames'], seconds=a['frames']/self.fps, session_start_frame=start_frame, text=a['texts'][index], motion=array(xyz.permute(1,2,0)), local_rot_mats=array(local), head_rot_mats=array(local[:,15]), left_wrist_rot_mats=array(local[:,20]), right_wrist_rot_mats=array(local[:,21]), global_orient=array(rot), transl=array(root), robot={'root_pos':array(xyz[:,0]),'root_rot_ang':(-yaw/2).tolist(),'next_root_rot_ang':float(-yaw[-1]/2),'root_yaw':yaw.tolist()}, coordinate_system='right-handed Y-up, metres; initial standing feet aligned once; native SMPL parent-local rotation basis; local root is identity, global_orient stores world root', done=a['frames']>=a['target'])


def main():
    try:
        with contextlib.redirect_stdout(sys.stderr):
            runtime = Runtime()
        emit(dict(ready=True, fps=runtime.fps, future_length=runtime.f))
    except Exception:
        traceback.print_exc(file=sys.stderr)
        emit(dict(error='DART initialization failed; see worker log'))
        return
    for line in sys.stdin:
        try:
            cmd = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr), runtime.torch.inference_mode():
                if cmd['op']=='begin': result=runtime.begin(cmd['request'])
                elif cmd['op']=='step': result=runtime.step()
                elif cmd['op']=='cancel': runtime.active=None; result={'cancelled':True}
                else: raise ValueError('Unknown operation')
            emit(result)
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            emit({'error':str(exc)})

if __name__=='__main__':
    main()
