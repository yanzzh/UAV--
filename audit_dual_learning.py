"""Audit paired result completeness; pool only identically configured cases across both batches."""
import json, hashlib
from pathlib import Path
from compare_dual_learning import compare
from analyze_dual import report

ROOT=Path(__file__).resolve().parent
RUNS=ROOT/'runs'
OUT=RUNS/'ddqn_dual'
COMMON={('ahead','fifo'),('cost','fifo'),('cost','reserve')}


def audit(folder,start,n,arms):
    expected={(nodes,s,r,q) for nodes in (60,80) for s in range(start,start+n) for r,q in arms}
    for path in sorted(folder.glob('*.json')):
        rows=json.loads(path.read_text())
        assert [row['flow'] for row in rows]==[1,2]
        keys=set()
        for x in rows:
            key=(x['nodes'],x['seed'],x['route'],x['sched'])
            keys.add(key)
            assert x['count']==40 and x['period']==50 and x['duration']==2000
            assert all(x[k]>=0 for k in ['ok','rejected','loss','timeout','wait','service'])
            assert sum(x[k] for k in ['ok','rejected','loss','timeout'])<=40
            assert x['changes']<=x['decisions']
        assert len(keys)==1
        expected.remove(key)
    assert not expected, sorted(expected)[:5]


def main():
    dev,first,extra=[RUNS/('dual_learn_'+k) for k in ('dev','hold','extra')]
    audit(dev,130000,12,{(r,'fifo') for r in ('pure','blend','safe','cost','adaptive')}|
          {('ahead','fair'),('ahead','reserve')})
    audit(first,134000,24,COMMON|{('ahead','reserve')})
    audit(extra,135000,24,COMMON)
    compare(dev,RUNS/'dual_v1')
    compare(first,None)
    compare(extra,None)
    pooled=RUNS/'dual_learn_pooled'
    pooled.mkdir(exist_ok=True)
    for source in (first,extra):
        for f in source.glob('*.json'):
            x=json.loads(f.read_text())[0]
            if (x['route'],x['sched']) in COMMON:
                (pooled/f.name).write_bytes(f.read_bytes())
    assert len(list(pooled.glob('*.json')))==288
    print('Pooled comparisons')
    compare(pooled,None)
    for folder in (dev,first,extra,pooled):
        report(folder)
    hashes={}
    files=[ROOT/f for f in ('run_dual.py','train_dual.py','collect_dual.py','compare_dual_learning.py',
            'audit_dual_learning.py','analyze_dual.py','stage1_routing/concurrent_simulator.py',
            'stage1_routing/dual_policy.py','stage1_routing/dual_observation.py',
            'stage1_routing/enhanced_routing_env.py','stage1_routing/dual_learning.py',
            'stage1_routing/dual_ddqn.py')]
    for p in files+sorted(OUT.glob('*.pt'))+sorted((OUT/'train').glob('*.npz')):
        hashes[str(p.relative_to(ROOT))]=hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(list(OUT.glob('*.pt')))==8 and len(list((OUT/'train').glob('*.npz')))==128
    (OUT/'hashes.json').write_text(json.dumps(hashes,indent=2))
    print('504 cases validated, 8 checkpoints, 128 training graphs.')

if __name__=='__main__':
    main()
