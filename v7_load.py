"""Expand the frozen route only after complete validation, without retuning."""
import csv,time,subprocess,sys
from v7 import run,Path,fcntl,json

if __name__=='__main__':
    with open('runs/v7_load.lock','a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=Path('runs/v7check/effects.csv')
        while not path.exists():
            with open('runs/v7.lock','a') as test:
                try:fcntl.flock(test,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:pass
                else:sys.exit('No active V7 worker. Resume selection and validation first.')
            time.sleep(60)
        with open('runs/v7.lock','a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            subprocess.run([sys.executable,'v7_report.py'],check=True)
            route=json.loads(Path('runs/v7choice.json').read_text())['route']
            with path.open() as f: rows=[a for a in csv.DictReader(f) if a['route']==route and a['sched']=='fifo']
            assert len(rows)==2 and all(int(a['n'])==32 for a in rows)
            if not all(float(a['critical_pp'])>=3 and float(a['lo'])>0 and float(a['normal_pp'])>=-2 and float(a['cost_pct'])<=5 for a in rows):
                print('Main endpoints not met. Revisit routing before load expansion.',flush=True)
                sys.exit(0)
            arms=[('ahead','fifo')]+[(route,q) for q in ('fifo','quota','soft','sustain')]
            run('v7load',140000,16,[(50,100),(50,25),(25,50)],3,arms)
            subprocess.run([sys.executable,'v7_report.py'],check=True)
