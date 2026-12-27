"""Restart with python3 v6_matrix.py. A file lock prevents duplicate writers."""
import fcntl
import hashlib
import json
from v6 import jobs,execute,Path
from v6_stats import summarize

def block(folder,route,start,count,traffic,reps):
    out=Path('runs')/folder
    out.mkdir(exist_ok=True)
    arms=[('ahead','fifo'),(route,'fifo'),(route,'quota'),(route,'switch')]
    batch=list(jobs(folder,start,count,traffic,reps,arms))
    files=['v6_matrix.py','v6.py','run_dual.py','stage1_routing/dual_observation.py',
           'stage1_routing/dual_learning.py','stage1_routing/concurrent_simulator.py',
           'stage1_routing/dual_policy.py','stage1_routing/enhanced_routing_env.py',
           'stage1_routing/dual_ddqn.py',*[f'runs/ddqn_rank/rank{i}.pt' for i in range(42,46)]]
    hashes={f:hashlib.sha256(Path(f).read_bytes()).hexdigest() for f in files}
    spec=json.dumps(dict(arms=arms,start=start,count=count,traffic=traffic,reps=reps,
                         cases=len(batch),sha256=hashes),indent=2)
    manifest=out/'protocol.json'
    if manifest.exists() and manifest.read_text()!=spec:
        raise RuntimeError('Protocol changed. Start a new folder.')
    manifest.write_text(spec)
    print(folder,len(batch),flush=True)
    execute(batch)
    expected={o/f'{n}_{t}_{r}_{s}_{p}_{d}.json' for o,n,t,r,s,p,d,c,k in batch}
    assert set(out.glob('*/*.json'))==expected
    summarize(out,reps)
    print(folder,'complete',flush=True)

if __name__=='__main__':
    with open('runs/v6_matrix.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        block('v6base','price',138000,16,[(50,50)],3)
        block('v6load','price',138000,16,[(50,100),(50,25),(25,50)],3)
