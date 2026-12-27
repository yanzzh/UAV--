"""Target 60 nodes at 60 originals/s, both flow splits, paired with V8 controls."""
from pathlib import Path
import fcntl,hashlib,json,sys
from v6 import jobs
sys.path.insert(0,str(Path('runs/v13src').resolve()))
from run13 import simulate
from v6_stats import summarize

def run():
    out=Path('runs/v13dev')
    base=Path('runs/v8load')
    controls=[('ahead','fifo')]+[('budget',q) for q in ('fifo','quota','soft','sustain','rescue')]
    arms=controls+[('thrift','fifo'),('reserveq','fifo'),('budget','fit'),('budget','fitcap')]
    traffic=[(50,25),(25,50)]
    batch=[j for j in jobs(out.name,142000,16,traffic,2,arms) if j[1]==60]
    files=['build_v13.py','v13.py','v6_stats.py',*json.loads((base/'protocol.json').read_text())['sha256'],*map(str,Path('runs/v13src').glob('*.py'))]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in sorted(files)}
    spec=json.dumps(dict(start=142000,count=16,nodes=[60],traffic=traffic,reps=2,arms=arms,sha256=hashes),indent=2)
    path=out/'protocol.json'
    if path.exists() and path.read_text()!=spec:raise RuntimeError('Version mismatch')
    path.write_text(spec)
    for o,n,t,r,s,p,d,c,k in batch:
        if (r,s) not in controls:continue
        f=o/f'{n}_{t}_{r}_{s}_{p}_{d}.json'
        cached=base/o.name/f.name
        assert all(x['channel']==k and x['critical_period']==c for x in json.loads(cached.read_text()))
        if not f.exists():
            tmp=f.with_suffix('.tmp')
            tmp.write_bytes(cached.read_bytes())
            tmp.replace(f)
        assert f.read_bytes()==cached.read_bytes()
    for i,job in enumerate(batch,1):
        simulate(job)
        if i%10==0:print(i,len(batch),flush=True)
    assert len(list(out.glob('*/*.json')))==len(batch)
    for f in out.glob('*/*.json'):
        a,b=json.loads(f.read_text())
        if a['sched'] in ('fit','fitcap'):
            assert a['filled_gaps']<=a['bypass_probes']
            assert sum(a['modes'].values())==a['attempts']+b['attempts']
            assert all(x['rejected']<=(0 if a['sched']=='fit' else x['count']//40) for x in (a,b))
        if a['route'] in ('thrift','reserveq'):
            assert a['committed_changes']<=a['count']+b['count']
    summarize(out,2)
    print('v13dev complete',flush=True)
if __name__=='__main__':
    with open('runs/v13.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
