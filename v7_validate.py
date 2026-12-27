"""Select one route jointly across densities, freeze before fresh paired runs."""
import csv
from v7 import run,Path,fcntl,json

def choose(rows):
    scores={}
    for r in ['price','margin','fusion','selective']:
        a=[d for d in rows if d['route']==r and d['sched']=='fifo']
        assert sorted(int(d['nodes']) for d in a)==[60,80]
        assert all(int(d['n'])==20 and int(d['reps'])==2 for d in a)
        gaps=[]
        for d in a:
            k,lo,b,c=map(float,[d['critical_pp'],d['lo'],d['normal_pp'],d['cost_pct']])
            gaps.append(max(0,3-k)+max(0,.001-lo)+max(0,-2-b)+max(0,c-5))
        scores[r]=[max(gaps),sum(gaps),-min(float(d['critical_pp']) for d in a)]
    return min(scores,key=scores.get),scores

if __name__=='__main__':
    with open('runs/v7.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with open('runs/v7dev/effects.csv') as f:
            route,scores=choose(list(csv.DictReader(f)))
        spec=json.dumps(dict(route=route,scores=scores),indent=2)
        path=Path('runs/v7choice.json')
        if path.exists() and path.read_text()!=spec:raise RuntimeError('Frozen choice changed')
        path.write_text(spec)
        print(spec,flush=True)
        arms=[('ahead','fifo')]+[(route,q) for q in ('fifo','quota','soft','sustain')]
        run('v7check',140000,32,[(50,50)],3,arms)
