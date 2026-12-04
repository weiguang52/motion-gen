"""Download only the pinned official Lite inference config and checkpoint."""
import argparse,hashlib,json,os
from pathlib import Path


def main():
 p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('vendor/hymotion_assets'));p.add_argument('--proxy');a=p.parse_args()
 root=Path(__file__).resolve().parents[1]
 if a.proxy:os.environ['HTTPS_PROXY']=a.proxy
 os.environ.setdefault('HF_HOME',str(root/'outputs/hymotion_download_cache'))
 from huggingface_hub import hf_hub_download
 manifest=json.loads((root/'configs/hymotion/pretrained_manifest.json').read_text())
 for row in manifest['files']:
  path=Path(hf_hub_download(manifest['repository'],row['file'],revision=manifest['revision'],local_dir=a.output))
  digest=hashlib.sha256()
  with path.open('rb') as stream:
   for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
  if path.stat().st_size!=row['bytes'] or digest.hexdigest()!=row['sha256']:raise RuntimeError('Checksum mismatch: '+row['file'])
  print('VERIFIED',row['file'])

if __name__=='__main__':main()
