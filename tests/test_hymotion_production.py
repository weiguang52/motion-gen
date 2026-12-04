import os
import unittest
from unittest.mock import patch
from fastapi import HTTPException
from serve.motion_cache import MotionResponseCache
from serve.generate_server import GenerateRequest,_hymotion_request,generate,health,app


class HYProductionTests(unittest.TestCase):
    def test_resolved_default_16_and_explicit_quality_reference(self):
        with patch.dict(os.environ,{'HYMOTION_DEFAULT_STEPS':'16'}):
            self.assertEqual(_hymotion_request(GenerateRequest(text='nod'))['sampling_steps'],16)
            self.assertEqual(_hymotion_request(GenerateRequest(text='nod',sampling_steps=50))['sampling_steps'],50)
        with patch.dict(os.environ,{'HYMOTION_DEFAULT_STEPS':'0'}):
            with self.assertRaises(HTTPException):_hymotion_request(GenerateRequest(text='nod'))

    def test_production_cache_default_and_bypass_keep_generation_options(self):
        class Fake:
            startup_s=0
            def __init__(self):self.calls=[]
            def sample(self,req):self.calls.append(req);return b'motion-result'
        backend=Fake()
        with patch.dict(os.environ,{'HYMOTION_DEFAULT_STEPS':'16','MOTION_CACHE':'1'}), patch.object(app.state,'backend','hymotion_lite',create=True), patch.object(app.state,'hymotion',backend,create=True), patch.object(app.state,'motion_cache',MotionResponseCache(),create=True):
            req=GenerateRequest(text='a person waves.',num_frames=60,seed=10)
            a=generate(req);b=generate(req)
            self.assertEqual(a.headers['x-motion-cache'],'MISS')
            self.assertEqual(b.headers['x-motion-cache'],'HIT')
            self.assertEqual(len(backend.calls),1)
            self.assertEqual(backend.calls[0]['sampling_steps'],16)
            self.assertEqual(generate(GenerateRequest(text=req.text,num_frames=60,seed=10,use_cache=False)).headers['x-motion-cache'],'BYPASS')
            self.assertEqual(len(backend.calls),2)
            self.assertTrue(health()['response_cache_default'])
            self.assertEqual(health()['default_sampling_steps'],16)

if __name__=='__main__':unittest.main()
