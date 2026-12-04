import argparse,json
from pathlib import Path
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from serve.render_dart_report import render
from tools.report_hymotion_durations import selected


def main():
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
 rows=[json.loads(line) for line in (a.root/'audit/results.jsonl').read_text().splitlines()]
 chosen=[r for r in rows if selected(r)];(a.root/'video_selection.json').write_text(json.dumps([r['id'] for r in chosen],indent=2))
 with ProcessPoolExecutor(max_workers=2) as pool:
  for path in pool.map(partial(render,follow_root=True),[a.root/'audit'/(r['id']+'.npy') for r in chosen]):print('RENDERED',path,flush=True)
 print('DURATION_VIDEOS_COMPLETE',len(chosen),flush=True)

if __name__=='__main__':main()
