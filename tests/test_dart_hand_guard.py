import copy
import unittest
import numpy as np
from serve.dart_hand_guard import expected_hand, assess_hand, choose_candidate


def motion(side='right', frames=8):
    a=np.zeros((frames,22,3));a[:,0]=[0,1,0];a[:,9]=[0,1.5,0]
    a[:,1]=[-.1,1,0];a[:,2]=[.1,1,0]
    for sign,shoulder,elbow,wrist in [(-1,16,18,20),(1,17,19,21)]:
        a[:,shoulder]=[sign*.2,1.5,0];a[:,elbow]=[sign*.2,1.2,0];a[:,wrist]=[sign*.2,.9,0]
    wrist=21 if side=='right' else 20
    a[:,wrist,1]=np.linspace(1.3,1.7,frames);a[:,wrist,2]=.1
    return a


class HandGuardTests(unittest.TestCase):
    def test_keywords(self):
        self.assertEqual(expected_hand('A person raises their RIGHT arm.'),'right')
        self.assertEqual(expected_hand('wave left hand'),'left')
        for text in ['wave both hands','left hand and right hand','turn left and wave right hand','walk forward','do not raise right hand','both arms','upright hand']:
            self.assertIsNone(expected_hand(text),text)

    def test_reversal_both_sides(self):
        self.assertFalse(assess_hand(motion('right'),30,'right')['reversed'])
        self.assertTrue(assess_hand(motion('left'),30,'right')['reversed'])
        self.assertTrue(assess_hand(motion('right'),30,'left')['reversed'])

    def test_root_translation_yaw_invariance(self):
        original=motion('right')
        yaw=.8;c,s=np.cos(yaw),np.sin(yaw)
        rotation=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        changed=original@rotation.T+np.arange(len(original))[:,None,None]*np.array([.3,.1,.2])
        a=assess_hand(original,30,'right');b=assess_hand(changed,30,'right')
        self.assertAlmostEqual(a['dominance'],b['dominance'],places=9)

    def test_retries_bounded_and_best_fallback(self):
        scores=[-.7,-.2,-.4,-.6];calls=[]
        def sample(i):calls.append(i);return i
        value,meta=choose_candidate(sample,lambda i:dict(dominance=scores[i],reversed=True),3)
        self.assertEqual(calls,[0,1,2,3]);self.assertEqual(value,1)
        self.assertTrue(meta['fallback']);self.assertEqual(meta['retries_used'],3)
        self.assertEqual(meta['selected_attempt'],1)

    def test_first_pass_no_retry(self):
        calls=[]
        def sample(i):calls.append(i);return i
        _,meta=choose_candidate(sample,lambda i:dict(dominance=.3,reversed=False),3)
        self.assertEqual(calls,[0]);self.assertEqual(meta['retries_used'],0)

    def test_zero_retries_and_ambiguous(self):
        _,meta=choose_candidate(lambda i:i,lambda i:dict(dominance=-1,reversed=True),0)
        self.assertEqual(meta['selected_attempt'],0);self.assertTrue(meta['fallback'])
        with self.assertRaises(ValueError):assess_hand(np.full((8,22,3),np.nan),30,'right')


class StateCommitTests(unittest.TestCase):
    def test_rejected_candidates_do_not_advance_history_or_rng(self):
        import torch
        from serve.dart_worker import Runtime
        runtime=Runtime.__new__(Runtime)
        runtime.variant='test';runtime.torch=torch;runtime.np=np;runtime.device='cpu';runtime.h=2;runtime.f=8;runtime.fps=30;runtime.guard_margin=.12
        state=dict(history=torch.zeros(1,2,1),betas=torch.zeros(1,10,10),gender='male',pelvis_delta=torch.zeros(1,3),transf_rotmat=torch.eye(3)[None],transf_transl=torch.zeros(1,1,3),yaw=None,frames=0,seed=7)
        runtime.sessions={'test':state};runtime.active=dict(sid='test',plan=[(0,8)],target=8,frames=0,index=0,texts=['wave right hand'],expected=['right'],guard=True,retries=3,cfg=5)
        commits=[]
        class Utility:
            def tensor_to_dict(self,x):return dict(value=x)
            def get_blended_feature(self,fd,use_predicted_joints):
                commits.append(fd['value'].clone())
                return dict(transf_rotmat=fd['transf_rotmat'],transf_transl=fd['transf_transl']), fd['value']
            def dict_to_tensor(self,x):return x
        runtime.utility=Utility()
        runtime.dataset=type('Dataset',(),{'normalize':staticmethod(lambda x:x)})()
        calls=[];base_rng=[]
        def candidate(s,a,n,index):
            self.assertEqual(s['frames'],0)
            self.assertTrue(torch.equal(s['history'],torch.zeros(1,2,1)))
            attempt=len(calls);calls.append(attempt);torch.rand(1)
            if attempt==0:base_rng.append(torch.get_rng_state().clone())
            return dict(xyz=torch.tensor(motion('left' if attempt==0 else 'right'),dtype=torch.float32),root=torch.zeros(n,3),rot=torch.eye(3).expand(n,3,3),local=torch.eye(3).expand(n,22,3,3),all_frames=torch.full((1,10,1),float(attempt)))
        runtime._candidate=candidate
        packet=runtime.step()
        self.assertEqual(calls,[0,1]);self.assertEqual(len(commits),2)
        self.assertTrue(torch.equal(commits[-1],torch.ones(1,2,1)))
        self.assertEqual(state['frames'],8)
        self.assertEqual(packet['meta']['retries_used'],1)
        self.assertEqual(packet['meta']['selected_attempt'],1)
        self.assertTrue(torch.equal(torch.get_rng_state(),base_rng[0]))

class TimelinePlanTests(unittest.TestCase):
    def runtime(self):
        import torch
        from serve.dart_worker import Runtime
        r=Runtime.__new__(Runtime);r.torch=torch;r.device='cpu';r.f=8;r.h=2;r.fps=20;r.cfg=5
        r.guard_enabled=True;r.guard_retries=3;r.guard_block=4;r.sessions={}
        r.fresh=lambda:{};r.encode=lambda model,texts,force_empty_zero:torch.zeros(len(texts),512)
        r.dataset=type('Dataset',(),{'clip_model':None})()
        return r

    def test_blocks_do_not_cross_text_boundaries(self):
        r=self.runtime();r.begin(dict(texts=['wave right hand']*3+['wave left hand']*3))
        self.assertEqual(r.active['plan'],[(0,24),(3,24)])

    def test_partial_final_block_and_off_path(self):
        r=self.runtime();r.begin(dict(text='wave right hand',num_frames=45))
        self.assertEqual(r.active['plan'],[(0,32),(0,13)])
        r.begin(dict(text='wave right hand',num_frames=45,hand_guard=False))
        self.assertEqual([n for i,n in r.active['plan']],[8,8,8,8,8,5])
        r.begin(dict(text='wave both hands',num_frames=45))
        self.assertEqual([n for i,n in r.active['plan']],[8,8,8,8,8,5])

class ApiOptionTests(unittest.TestCase):
    def test_dart_options_rejected_for_mdm(self):
        from fastapi import HTTPException
        from serve.generate_server import GenerateRequest, _reject_dart_options
        _reject_dart_options(GenerateRequest(text='wave'))
        for key,value in [('seed',0),('hand_guard',False),('guidance_scale',7.5),('hand_guard_block_primitives',4)]:
            with self.assertRaises(HTTPException):_reject_dart_options(GenerateRequest(text='wave',**{key:value}))

    def test_retry_and_cfg_bounds(self):
        from pydantic import ValidationError
        from serve.generate_server import GenerateRequest
        for fields in [dict(hand_guard_retries=9),dict(hand_guard_retries=-1),dict(guidance_scale=float('nan')),dict(guidance_scale=0),dict(hand_guard_block_primitives=5)]:
            with self.assertRaises(ValidationError):GenerateRequest(text='wave',**fields)

if __name__=='__main__':unittest.main()
