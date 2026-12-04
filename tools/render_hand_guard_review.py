"""Render a declared fixed subset; raw audit rows/NPY remain available for all cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from serve.render_dart_report import render


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();paths=[]
 for variant in ['babel','humanml3d']:
  directory=a.root/('block_'+variant)
  for seed in [20,21]:
   for prompt in ['wave_left','wave_right','raise_left','raise_right']:
    for guard in [0,1]:paths.append(directory/f'{prompt}_s{seed:02d}_g{guard}.npy')
  for explicit in [0,1]:paths.append(a.root/('extras_'+variant)/f'state_s50_explicit{explicit}.npy')
 with ProcessPoolExecutor(max_workers=2) as pool:
  for result in pool.map(render,paths):print('RENDERED',result,flush=True)
 print('REVIEW_RENDERED',len(paths),flush=True)

if __name__=='__main__':main()
