import json,tempfile,unittest
from pathlib import Path
from serve.hymotion_prewarm import fill_response_cache
from serve.motion_cache import MotionResponseCache
from serve.generate_server import GenerateRequest,_hymotion_request


class PrewarmTests(unittest.TestCase):
    def test_validated_list_fills_lru_and_first_client_hits(self):
        class Fake:
            def __init__(self):self.calls=0
            def sample(self,req):self.calls+=1;return b'valid-npy'
        backend=Fake();cache=MotionResponseCache(4)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'warm.json';p.write_text(json.dumps([dict(text='nod',num_frames=60,seed=10)]))
            rows=fill_response_cache(p,backend,cache,lambda row:_hymotion_request(GenerateRequest(**row)))
        req=_hymotion_request(GenerateRequest(text='nod',num_frames=60,seed=10))
        self.assertEqual(cache.sample('hymotion_lite',req,backend.sample,True)[1],'HIT')
        self.assertEqual(backend.calls,1);self.assertEqual(rows[0]['cache'],'MISS')

    def test_rejects_invalid_fields_and_item_limit_before_inference(self):
        class Fake:
            def sample(self,r):raise AssertionError('Must validate first')
        for rows in [[{'text':'nod','continue_from_previous':True}],[{'text':'nod'}]*3]:
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'warm.json';p.write_text(json.dumps(rows))
                with self.assertRaises(ValueError):fill_response_cache(p,Fake(),MotionResponseCache(2),lambda row:row)

if __name__=='__main__':unittest.main()
