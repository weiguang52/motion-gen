import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from serve.render_dart_report import render


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
 paths=sorted((a.root/'audit').glob('*.npy'))
 with ProcessPoolExecutor(max_workers=2) as pool:
  for output in pool.map(render,paths):print('RENDERED',output,flush=True)
 print('HY_VIDEOS_COMPLETE',len(paths),flush=True)

if __name__=='__main__':main()
