"""Select one route jointly across densities, freeze before fresh paired runs."""
import csv
from v8 import run,Path,fcntl,json

def choose(rows):
    scores={}
    for r in ['price','margin','budget','horizon']:
        a=[d for d in rows if d['route']==r and d['sched']=='fifo']
        assert sorted(int(d['nodes']) for d in a)==[60,80]
        assert all(int(d['n'])==20 and int(d['reps'])==2 for d in a)
        gaps=[]
        for d in a:
            k,lo,b,c=map(float,[d['critical_pp'],d['lo'],d['normal_pp'],d['cost_pct']])
            gaps.append(max(0,3-k)+max(0,.001-lo)+max(0,-2-b)+max(0,c-5))
        # Among feasible candidates, prefer 2 pp of cost headroom
        # and positive ordinary delivery before maximizing critical gain.
        reserve=max(max(0,float(d['cost_pct'])-3)+max(0,-float(d['normal_pp'])) for d in a)
        scores[r]=[max(gaps),sum(gaps),reserve,-min(float(d['critical_pp']) for d in a)]
    return min(scores,key=scores.get),scores

if __name__=='__main__':
    with open('runs/v8.lock','a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        import subprocess,sys
        def report():
            subprocess.run([sys.executable,'v8_report.py'],check=True)
        report()
        with open('runs/v8dev/effects.csv') as f:
            route,scores=choose(list(csv.DictReader(f)))
        spec=json.dumps(dict(route=route,scores=scores),indent=2)
        path=Path('runs/v8choice.json')
        if path.exists() and path.read_text()!=spec:raise RuntimeError('Frozen choice changed')
        path.write_text(spec)
        print(spec,flush=True)
        arms=[('ahead','fifo')]+[(route,q) for q in ('fifo','quota','soft','sustain','rescue')]
        run('v8check',142000,32,[(50,50)],3,arms)

        report()
        run('v8load',142000,16,[(50,100),(50,25),(25,50)],3,arms)
        report()
