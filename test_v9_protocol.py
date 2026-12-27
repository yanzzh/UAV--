"""Small deterministic checks, independent of whether the experiment is complete."""
import unittest,json,tempfile
from v9 import Path,simulate,jobs
from v9_validate import score_modes,score_routes
from v9_report import analyze

class TestProtocol(unittest.TestCase):
    def test_controls(self):
        with tempfile.TemporaryDirectory() as root:
            for job in jobs(root,141000,1,[(50,50)],1,[('ahead','fifo'),('margin','fifo'),('margin','rescue')]):
                simulate(job)
                out,n,t,r,q,p,d,c,k=job
                name=f'{n}_{t}_{r}_{q}_{p}_{d}.json'
                self.assertEqual((out/name).read_bytes(),(Path('runs/v8dev')/out.name/name).read_bytes())

    def test_no_rejection(self):
        with tempfile.TemporaryDirectory() as root:
            for job in jobs(root,141000,1,[(50,25)],1,[('guarded','balance'),('trade','drain')]):
                simulate(job)
                out,n,t,r,q,p,d,c,k=job
                a,b=json.loads((out/f'{n}_{t}_{r}_{q}_{p}_{d}.json').read_text())
                self.assertEqual((a['count'],b['count']),(40,80))
                self.assertEqual(a['rejected']+b['rejected'],0)
                self.assertEqual(sum(a['modes'].values()),a['attempts']+b['attempts'])
                self.assertNotIn('quota',a['modes'])

    def test_selection(self):
        cases=[]
        for r,c in zip(('price','margin','budget','horizon','trade','guarded'),(7,6,5,4,3,2)):
            for n in (60,80):
                cases.append(dict(route=r,sched='fifo',nodes=n,n=20,reps=2,critical_pp=5,lo=1,normal_pp=0,cost_pct=c))
        scores=score_routes(cases)
        self.assertEqual(min(scores,key=scores.get),'trade')
        rows=[dict(sched=s,reference='margin_fifo',critical=0,normal=0,cost=0,timeout1=k,timeout2=0)
              for s,k in zip(('drain','balance','rescue'),(0,-1,2)) for n in (60,80)]
        scores=score_modes(rows)
        self.assertEqual(min(scores,key=scores.get),'balance')
if __name__=='__main__':unittest.main()
