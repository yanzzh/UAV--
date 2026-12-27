import unittest,json,tempfile
from v10 import simulate,jobs,Path
class V10Tests(unittest.TestCase):
    def test_frozen(self):
        with tempfile.TemporaryDirectory() as folder:
            for job in jobs(folder,142000,1,[(50,50)],1,[('ahead','fifo'),('budget','fifo'),('budget','sustain')]):
                simulate(job)
                out,n,t,r,q,p,d,c,k=job
                name=f'{n}_{t}_{r}_{q}_{p}_{d}.json'
                got=json.loads((out/name).read_text())
                for item in got:self.assertEqual(item.pop('holds'),0)
                self.assertEqual(got,json.loads((Path('runs/v8check')/out.name/name).read_text()))

    def test_deadlines(self):
        with tempfile.TemporaryDirectory() as folder:
            for job in jobs(folder,142000,1,[(50,25)],1,[('hybrid','meter'),('terminal','stagger')]):
                simulate(job)
                out,n,t,r,q,p,d,c,k=job
                a,b=json.loads((out/f'{n}_{t}_{r}_{q}_{p}_{d}.json').read_text())
                self.assertEqual((a['count'],b['count']),(40,80))
                self.assertTrue(0<a['holds']<=80)
                self.assertEqual(sum(a['modes'].values()),a['attempts']+b['attempts'])
                for x in [a,b]:
                    self.assertLessEqual(x['rejected'],x['count']//40 if q=='meter' else 0)
if __name__=='__main__':unittest.main()
