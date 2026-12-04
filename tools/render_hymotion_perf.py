import argparse,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import numpy as np
from tools.report_hymotion_perf import selected
from serve.render_dart_report import render


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();root=a.root
    old=Path('outputs/tacd_issue5_20261204/comparison_v1').resolve();todo=[];reuse=[]
    for folder in ['fp32','bf16','compile_fp32','fp32_rope','compile_cuda']:
        f=root/folder/'results.jsonl'
        if not f.exists():continue
        for row in map(json.loads,f.read_text().splitlines()):
            if not row['success'] or not selected(row):continue
            path=root/folder/(row['id']+'.npy');target=path.with_suffix('.mp4')
            data=np.load(path,allow_pickle=True).item();reference=old/('hy16_'+row['stem']+'.npy')
            same=False
            if reference.exists():
                original=np.load(reference,allow_pickle=True).item()
                same=all(np.array_equal(data[k],original[k]) for k in ['motion','local_rot_mats','global_orient','transl','native_rot6d'])
            if same and reference.with_suffix('.mp4').exists():
                if not target.exists():target.symlink_to(reference.with_suffix('.mp4'))
                reuse.append(str(target));continue
            if not target.exists():todo.append(path)
    (root/'video_reuse.json').write_text(json.dumps(dict(reused_after_bitexact_check=reuse,newly_rendered=[str(x.with_suffix('.mp4')) for x in todo]),indent=2))
    with ProcessPoolExecutor(max_workers=2) as pool:
        for file in pool.map(partial(render,follow_root=True),todo):print('RENDERED',file,flush=True)
    print('PERF_VIDEOS_COMPLETE',len(reuse),len(todo),flush=True)

if __name__=='__main__':main()
