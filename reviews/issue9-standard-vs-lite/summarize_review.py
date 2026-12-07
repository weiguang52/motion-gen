import json,csv,collections,statistics,shutil,re
from pathlib import Path
import numpy as np
from tools.hymotion_1b_diagnostics import characterize
p=Path(__file__).resolve().parent
rows=[]
for variant in ('lite','standard'):
 for line in (p/(variant+'_c1')/'results.jsonl').read_text().splitlines():
  r=json.loads(line)
  if r['group']!='core':continue
  v=np.load(p/(variant+'_c1')/(r['stem']+'.npy'),allow_pickle=True).item();d=characterize(v);xyz=v['motion'][0].transpose(2,0,1);n=len(xyz)
  low=xyz[:,0,1]<.55;stand=xyz[:,0,1]>.85
  rel=xyz[:,21]-xyz[:,9];speed=np.r_[0,np.linalg.norm(np.diff(rel,axis=0),axis=-1)*30];active=speed>.15
  row=dict(variant=variant,steps=r['steps'],action=r['action'],seed=r['seed'],stem=r['stem'],**d)
  row['head_to_chest_span_ratio']=d['head_relative_chest_excursion_deg']/max(d['chest_world_excursion_deg'],1e-6)
  side='left' if r['action']=='left_wave' else 'right';other='right' if side=='left' else 'left'
  row['requested_wrist_dominant_proxy']=d[side+'_wrist_relative_travel_m']>.3 and d[side+'_wrist_relative_travel_m']>1.2*d[other+'_wrist_relative_travel_m']
  row['low_pelvis_fraction']=float(low.mean());row['last_second_low_fraction']=float(low[-30:].mean());row['active_wrist_fraction_while_low']=float((active&low).sum()/max(active.sum(),1))
  def first_run(mask,start=0):
   for i in range(start,len(mask)-8):
    if mask[i:i+9].all():return i
   return None
  seated=first_run(low);wave=first_run(low&active,seated or 0);rise=first_run(stand,(wave+9) if wave is not None else n)
  row['ordered_stand_low_active_rise_proxy']=bool(stand[:9].all() and seated is not None and wave is not None and rise is not None)
  rows.append(row)
(p/'quality_per_clip.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
summary=[]
for key in sorted(set((r['variant'],r['steps'],r['action']) for r in rows)):
 rs=[r for r in rows if (r['variant'],r['steps'],r['action'])==key]
 summary.append(dict(variant=key[0],steps=key[1],action=key[2],n=len(rs),head_span_deg_mean=statistics.mean(r['head_relative_chest_excursion_deg'] for r in rs),chest_span_deg_mean=statistics.mean(r['chest_world_excursion_deg'] for r in rs),head_chest_ratio_mean=statistics.mean(r['head_to_chest_span_ratio'] for r in rs),requested_side_dominant_count=sum(r['requested_wrist_dominant_proxy'] for r in rs),low_fraction_mean=statistics.mean(r['low_pelvis_fraction'] for r in rs),last_second_low_mean=statistics.mean(r['last_second_low_fraction'] for r in rs),wave_activity_in_low_mean=statistics.mean(r['active_wrist_fraction_while_low'] for r in rs),ordered_proxy_count=sum(r['ordered_stand_low_active_rise_proxy'] for r in rs)))
(p/'quality_summary.json').write_text(json.dumps(summary,indent=2))
with (p/'quality_summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=summary[0].keys());w.writeheader();w.writerows(summary)
protocol='''# Exploratory geometry diagnostics (not semantic success rates)
All core clips, compile1, three seeds per action/step/model. Head excursion is head relative to chest; chest excursion is world orientation. Span ratio is diagnostic and may be unstable near zero chest motion. Requested-side proxy means requested wrist travel relative to chest exceeds 0.3m and 1.2x opposite wrist travel; it cannot distinguish waving from pointing or torso compensation. Floor proxy uses pelvis y<0.55m; standing proxy y>0.85m. These thresholds are exploratory and NOT calibrated labels, and cannot establish floor contact, distinguish chair sitting or score kneeling. Activity uses chest-relative right wrist speed>0.15m/s. Ordered proxy requires first 9 frames standing, then 9 low frames, then 9 low+active frames, then 9 standing frames. It neither proves natural transitions nor excludes all early waving. No manual side-hit, floor-hold or temporal success rate has been measured. Human review remains required. All raw values and videos are provided; do not rank models from proxies alone.
'''
(p/'diagnostic_protocol.md').write_text(protocol)
print('QUALITY',len(rows),len(summary))
for r in summary:
 if r['action'] in ('left_wave','right_wave','floor_wave','sit_wave_rise','nod','shake'):print(r['variant'],r['steps'],r['action'], 'side',r['requested_side_dominant_count'],'low',round(r['low_fraction_mean'],3),'order',r['ordered_proxy_count'],'head/chest',round(r['head_span_deg_mean'],1),round(r['chest_span_deg_mean'],1))
