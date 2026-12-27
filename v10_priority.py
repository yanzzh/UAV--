"""Compute the first frozen V10 validation cases with an isolated temp file.
Stop as the existing queue approaches V10. Never replace a finished result.
"""
import os,tempfile,fcntl,hashlib,json
from pathlib import Path
from v10 import jobs,simulate
def main():
    import time
    choice=json.loads(Path('runs/v10choice.json').read_text())
    r,s=choice['route'],choice['scheduler']
    arms=[('ahead','fifo')]+[(r,q) for q in ('fifo','quota','soft','sustain',s)]
    folder=Path('runs/v10check')
    dev=json.loads(Path('runs/v10dev/protocol.json').read_text())
    for file,h in dev['sha256'].items():
        assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==h
    for f in ['runs/v8.lock','runs/v9.lock','runs/v10_validate.lock']:
        with open(f,'a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            raise RuntimeError('Original batch no longer queued')
    if (folder/'effects.csv').exists():return
    batch=list(jobs('v10check',144000,32,[(50,50)],3,arms))
    spec=json.dumps(dict(start=144000,count=32,traffic=[(50,50)],reps=3,arms=arms,sha256=dev['sha256']),indent=2)
    if (folder/'protocol.json').exists():assert (folder/'protocol.json').read_text()==spec
    else:(folder/'protocol.json').write_text(spec)
    with tempfile.TemporaryDirectory(dir='runs') as temp:
        for i,(o,n,t,route,q,p,d,c,k) in enumerate(batch[:72],1):
            if len(list(Path('runs/v9load').glob('*/*.json')))>=1600:break
            name=f'{n}_{t}_{route}_{q}_{p}_{d}.json'
            result=o/name
            if result.exists():
                assert all(x['channel']==k for x in json.loads(result.read_text()))
                continue
            stage=Path(temp)/o.name
            stage.mkdir(exist_ok=True)
            simulate((stage,n,t,route,q,p,d,c,k))
            generated=stage/name
            assert all(x['channel']==k for x in json.loads(generated.read_text()))
            try:os.link(generated,result)
            except FileExistsError:assert generated.read_bytes()==result.read_bytes()
            print(i,name,flush=True)
            time.sleep(1)
if __name__=='__main__':main()
