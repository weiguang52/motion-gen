"""Download only the official inference assets and verify their frozen SHA256."""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import gdown


def main():
    p=argparse.ArgumentParser();p.add_argument('--dart-root',type=Path,default=Path('vendor/DART_upstream'));p.add_argument('--proxy',default=None);p.add_argument('--workers',type=int,default=2);args=p.parse_args()
    manifest=json.loads((Path(__file__).resolve().parents[1]/'configs/dart/pretrained_manifest.json').read_text())
    root=args.dart_root.resolve()
    def download(row):
        destination=(root/row['path']).resolve()
        if not destination.is_relative_to(root):raise ValueError('Manifest path outside DART_ROOT')
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():
            gdown.download(id=row['drive_id'],output=str(destination),quiet=False,resume=True,proxy=args.proxy,timeout=60)
        digest=hashlib.sha256(destination.read_bytes()).hexdigest()
        if destination.stat().st_size!=row['bytes'] or digest!=row['sha256']:
            raise RuntimeError('Checksum mismatch: '+row['path']+'; file retained for inspection')
        return row['path']
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for path in pool.map(download,manifest):print('VERIFIED',path)

if __name__=='__main__':main()
