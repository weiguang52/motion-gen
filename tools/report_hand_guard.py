"""Summarize paired guard audits without treating internal acceptance as success."""
import argparse
import html
import json
from pathlib import Path
import numpy as np
from scipy.stats import binomtest


def summary(rows):
    pairs={}
    for row in rows:pairs.setdefault((row['seed'],row['prompt_id']),{})[row['guard']]=row
    assert all(set(x)=={False,True} for x in pairs.values())
    wins=sum(not p[False]['score']['success'] and p[True]['score']['success'] for p in pairs.values())
    losses=sum(p[False]['score']['success'] and not p[True]['score']['success'] for p in pairs.values())
    seed_diffs={}
    for (seed,prompt),p in pairs.items():seed_diffs[seed]=seed_diffs.get(seed,0)+int(p[True]['score']['success'])-int(p[False]['score']['success'])
    distribution={0:1}
    for diff in seed_diffs.values():
        updated={}
        for total,count in distribution.items():
            for sign in [-1,1]:updated[total+sign*diff]=updated.get(total+sign*diff,0)+count
        distribution=updated
    observed=abs(sum(seed_diffs.values()))
    cluster_p=sum(count for total,count in distribution.items() if abs(total)>=observed)/sum(distribution.values())
    rng=np.random.default_rng(20261204);differences=np.array(list(seed_diffs.values()),dtype=float)/(len(pairs)/len(seed_diffs))
    boot=rng.choice(differences,(10000,len(differences)),replace=True).mean(axis=1)
    p=binomtest(wins,wins+losses,.5).pvalue if wins+losses else 1.
    result=dict(n=len(pairs),wins=wins,losses=losses,delta_pp=(wins-losses)/len(pairs)*100,mcnemar_exact_p=float(p),seed_cluster_permutation_p=float(cluster_p),seed_cluster_bootstrap_delta95_pp=(np.quantile(boot,[.025,.975])*100).tolist(),arms={})
    for guard in [False,True]:
        group=[r for r in rows if r['guard']==guard]
        def stats(values):return dict(mean=float(np.mean(values)),p50=float(np.median(values)),p95=float(np.percentile(values,95)),max=float(np.max(values)))
        intervals=[b-a for r in group for a,b in zip(r['timing']['chunk_arrivals_s'],r['timing']['chunk_arrivals_s'][1:])]
        result['arms'][str(int(guard))]=dict(success=sum(r['score']['success'] for r in group),total=len(group),first_s=stats([r['timing']['first_packet_s'] for r in group]),total_s=stats([r['timing']['total_s'] for r in group]),inter_chunk_s=stats(intervals),total_retries=sum(r['total_retries'] for r in group),triggered_chunks=sum(r['triggered_chunks'] for r in group),fallback_chunks=sum(r['fallback_chunks'] for r in group),chunks=sum(r['timing']['chunks'] for r in group),max_joint_step_m=stats([r['max_joint_step_m'] for r in group]))
    result['reference_gate_pass']=bool(result['delta_pp']>=10-1e-8 and p<.05)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);args=p.parse_args();root=args.root
    reports={}
    for folder in ['babel','humanml3d','block_babel','block_humanml3d']:
        rows=[json.loads(line) for line in (root/folder/'results.jsonl').read_text().splitlines()]
        s=summary(rows);s['by_prompt']={name:summary([r for r in rows if r['prompt_id']==name]) for name in sorted({r['prompt_id'] for r in rows})};reports[folder]=s
    (root/'summary.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2))
    print(json.dumps({k:{x:v[x] for x in ['n','wins','losses','delta_pp','mcnemar_exact_p','seed_cluster_permutation_p','reference_gate_pass']} for k,v in reports.items()},indent=2))

if __name__=='__main__':main()
