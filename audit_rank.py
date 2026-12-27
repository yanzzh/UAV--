"""Integrity checks, topology sensitivity and a reproducibility manifest for rank experiments."""
from pathlib import Path
import csv, json, hashlib
import numpy as np
from rank_stats import summarize
from analyze_dual import read

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
TRAIN=RUNS/'ddqn_rank'

def check_cases(folder,arms,start,n):
    expected={(nodes,i,r,s) for nodes in (60,80) for i in range(start,start+n) for r,s in arms}
    count=len(expected)
    for file in folder.glob('*.json'):
        rows=json.loads(file.read_text())
        assert [x['flow'] for x in rows]==[1,2]
        case={(x['nodes'],x['seed'],x['route'],x['sched']) for x in rows}
        assert len(case)==1
        expected.remove(case.pop())
        for r in rows:
            assert r['count']==40 and r['duration']==2000 and r['period']==50
            assert 0<=r['changes']<=r['decisions']
            assert all(0<=r[k]<=40 for k in ['ok','timeout','rejected','loss'])
            assert r['ok']+r['timeout']+r['rejected']+r['loss']<=40
            assert r['service']>=0 and r['wait']>=0
            if r['sched'] in ('soft','fifo'): assert r['rejected']==0
            if r['sched'] in ('quota','pressure'): assert 10*r['rejected']<=r['count']
    assert not expected, sorted(expected)[:5]
    print(folder.name,count,'cases checked')


def sensitivity(out,dev=False):
    data=read(out)
    if dev:
        for k,v in read(RUNS/'dual_v1').items():
            if k[1:]==('ahead','fifo'):data[k]=v
    with (out/'sensitivity.csv').open('w') as f, (out/'by_topology.csv').open('w') as g:
        w,z=csv.writer(f),csv.writer(g)
        w.writerow('nodes route sched ref_route ref_sched n mean median min_loo max_loo win tie loss'.split())
        z.writerow('nodes seed route sched ref_route ref_sched critical_pp normal_pp service_delta_ms wait_critical_delta_ms critical_timeout_pp critical_loss_pp rejection_critical_pp'.split())
        for (n,r,s),a in sorted(data.items()):
            if r=='ahead': continue
            refs=[('ahead','fifo')] if s=='fifo' else [(r,'fifo'),(r,'reserve')]
            for rr,ss in refs:
                if (rr,ss)==(r,s) or (n,rr,ss) not in data: continue
                b=data[n,rr,ss]
                assert set(a)==set(b)
                ds=[]
                for k in sorted(a):
                    d=a[k]-b[k]
                    ds.append(d[0])
                    z.writerow([n,k[0],r,s,rr,ss,*np.round(d[[0,1,2,3,5,7,9]],4)])
                d=np.array(ds)
                loo=(d.sum()-d)/(len(d)-1)
                w.writerow([n,r,s,rr,ss,len(d),*np.round([d.mean(),np.median(d),loo.min(),loo.max()],4),
                            sum(d>0),sum(d==0),sum(d<0)])


if __name__=='__main__':
    dev,hold=RUNS/'rank_dev',RUNS/'rank_hold'
    check_cases(dev,{('rank','fifo'),('rankmix','fifo'),('lean','fifo'),('cost','soft'),('cost','quota')},130000,12)
    check_cases(hold,{('ahead','fifo'),('cost','fifo'),('rankmix','fifo'),('rankmix','soft'),('rankmix','reserve'),('rankmix','quota')},136000,32)
    check_cases(RUNS/'rank_pressure',{('rankmix','pressure')},136000,32)
    summarize(RUNS/'rank_pressure')
    replay=RUNS/'rank_replay'
    check_cases(replay,{('rankmix','fifo')},134000,24)
    summarize(replay)
    for out in (dev,hold):
        summarize(out,out==dev)
        sensitivity(out,out==dev)
    files=[ROOT/f for f in ['collect_rank.py','train_rank.py','run_dual.py','rank_stats.py','audit_rank.py',
        'stage1_routing/dual_ddqn.py','stage1_routing/dual_learning.py','stage1_routing/dual_policy.py',
        'stage1_routing/dual_teacher.py','stage1_routing/dual_observation.py','stage1_routing/concurrent_simulator.py',
        'stage1_routing/enhanced_routing_env.py','analyze_dual.py']]
    for s in range(42,46):
        files.append(TRAIN/f'rank{s}.pt')
        assert json.loads((TRAIN/f'rank{s}.json').read_text())['steps']==2000
    for s in range(82000,82192):
        files.extend([TRAIN/f'train/{s}.npz',TRAIN/f'train/{s}.npy'])
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (TRAIN/'manifest.json').write_text(json.dumps(hashes,indent=2))
