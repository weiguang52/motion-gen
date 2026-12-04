"""Render raw exported DART coordinates: fixed front/side views, no floor fixing."""
import argparse
import html
import json
import subprocess
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PARENTS=[-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19]
EDGES=[(p,j) for j,p in enumerate(PARENTS) if p>=0]


def render(path,follow_root=False):
    r=np.load(path,allow_pickle=True).item();xyz=r['motion'][0].transpose(2,0,1);fps=r['fps']
    world_xyz=xyz.copy()
    if follow_root:
        xyz[:,:,0]-=world_xyz[:,0:1,0]
        xyz[:,:,2]-=world_xyz[:,0:1,2]
    local=r['local_rot_mats'][0];glob=r['global_orient'][0]
    allrot=np.empty_like(local)
    for j,p in enumerate(PARENTS):allrot[:,j]=glob if p<0 else allrot[:,p]@local[:,j]
    fig,axes=plt.subplots(1,2,figsize=(8,4),dpi=100)
    for ax,dimension,name in zip(axes,[0,2],['Front: X / Y','Side: Z / Y']):
        low=xyz[:,:,dimension].min();high=xyz[:,:,dimension].max();mid=(low+high)/2
        half=max((high-low)/2+.2,.75)
        ax.set(xlim=(mid-half,mid+half),ylim=(min(-.08,xyz[:,:,1].min()-.1),max(1.9,xyz[:,:,1].max()+.15)),title=name)
        ax.set_aspect('equal');ax.grid(alpha=.2);ax.axhline(0,color='gray',lw=1)
    lines=[[ax.plot([],[],color='#2563eb' if j in (14,17,19,21) else '#333333',lw=2)[0] for p,j in EDGES] for ax in axes]
    markers=[ax.plot([],[],'o',ms=3,color='#555')[0] for ax in axes]
    headings=[[ax.plot([],[],color=color,lw=2)[0] for color in ['#ef4444','#22c55e','#a855f7']] for ax in axes]
    title=fig.suptitle('')
    fig.tight_layout(rect=(0,0,1,.9))
    output=path.with_suffix('.mp4')
    proc=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','800x400','-r',str(fps),'-i','-','-an','-c:v','libx264','-crf','23','-pix_fmt','yuv420p',str(output)],stdin=subprocess.PIPE)
    for t,frame in enumerate(xyz):
        for k,(ax,dimension) in enumerate(zip(axes,[0,2])):
            for line,(p,j) in zip(lines[k],EDGES):line.set_data(frame[[p,j],dimension],frame[[p,j],1])
            markers[k].set_data(frame[:,dimension],frame[:,1])
            for axis,line in enumerate(headings[k]):
                end=frame[15]+allrot[t,15,:,axis]*.14
                line.set_data([frame[15,dimension],end[dimension]],[frame[15,1],end[1]])
        title.set_text(f"{path.stem} | {fps} fps | {t/fps:.2f}s | blue=right arm; head RGB=local XYZ")
        if follow_root:title.set_text(f"{path.stem} | {t/fps:.2f}s | root X/Z={world_xyz[t,0,0]:.2f}/{world_xyz[t,0,2]:.2f}m | follow XZ")
        fig.canvas.draw();proc.stdin.write(np.asarray(fig.canvas.buffer_rgba())[:,:,:3].tobytes())
        if t in (0,len(xyz)//2,len(xyz)-1):fig.savefig(path.with_name(path.stem+f'_frame{t:04d}.png'))
    proc.stdin.close()
    if proc.wait()!=0:raise RuntimeError('ffmpeg failed')
    plt.close(fig)
    return output


def main():
    p=argparse.ArgumentParser();p.add_argument('directory');args=p.parse_args();root=Path(args.directory)
    for variant in ('babel','humanml3d'):
        directory=root/variant
        if not (directory/'metrics.json').exists():continue
        for f in sorted(directory.glob('*.npy')):
            if f.stem.startswith('sequence_'):continue
            render(f);print('RENDERED',f,flush=True)

if __name__=='__main__':main()
