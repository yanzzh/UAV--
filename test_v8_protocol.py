"""Ensure frozen V7 control policies still have identical traces in aggregate."""
import tempfile,json
from v8 import simulate,Path
from v6 import jobs
def check():
    with tempfile.TemporaryDirectory() as folder:
        for job in jobs(folder,140000,1,[(50,50)],1,[('ahead','fifo'),('margin','fifo'),('margin','sustain')]):
            simulate(job)
            out,n,seed,r,q,p,d,c,k=job
            name=f'{n}_{seed}_{r}_{q}_{p}_{d}.json'
            assert json.loads((out/name).read_text())==json.loads((Path('runs/v7check')/out.name/name).read_text()),name
            print(name,'OK',flush=True)
if __name__=='__main__':check()
