"""Build a separate version without modifying the frozen V6 protocol."""
from pathlib import Path
import hashlib,json

out=Path('runs/v7src')
out.mkdir(parents=True,exist_ok=True)
manifest=json.loads(Path('runs/v6base/protocol.json').read_text())
for f,h in manifest['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:
        raise RuntimeError(f)

s=Path('stage1_routing/dual_learning.py').read_text()
s=s.replace('from .dual_policy','from stage1_routing.dual_policy')
s=s.replace("        if method in ('margin','economy'):", """        if method in ('fusion','selective'):
            # Reuse the margin rule, and price slow progress under low urgency.
            priority=bool(self.e.current_packet.priority)
            air=12*x[ids,1]*(1+.1*x[ids,2])
            surplus=air-2000*x[ids,0]/130
            if method=='fusion':
                score-=(.004 if priority else .023)*np.clip(surplus,-5,16)
            else:
                # Penalize only inefficient detours with little deadline slack.
                slack=x[ids[0],13]*100
                price=.026 if slack<10 else .008
                score-=price*np.clip(surplus,0,16)
            method='margin'
        if method in ('margin','economy'):""")
(out/'learning7.py').write_text(s)
s=Path('stage1_routing/concurrent_simulator.py').read_text()
s=s.replace("'pressure', 'switch')","'pressure', 'switch', 'sustain')").replace("self.scheduler=='switch'","self.scheduler in ('switch','sustain')").replace("if discipline == 'switch':","if discipline in ('switch','sustain'):")
s=s.replace('                    discipline=choose_mode(ages,delay_avg[node])','''                    discipline=choose_mode(ages,delay_avg[node])
                    if self.scheduler=='sustain' and discipline=='quota':
                        # Require both recent delay and current backlog to reject.
                        if delay_avg[node]<4 or max(ages)<8:
                            discipline='soft' ''')
s=s.replace('if (10*(rejected','cap=20 if self.scheduler==\'sustain\' else 10\n                            if (cap*(rejected')
(out/'sim7.py').write_text(s)
s=Path('run_dual.py').read_text().split("if __name__")[0]
s=s.replace('stage1_routing.concurrent_simulator','sim7').replace('stage1_routing.dual_learning','learning7').replace("'margin','economy'","'margin','economy','fusion','selective'").replace('ROOT = Path(__file__).resolve().parent','ROOT = Path.cwd()')
(out/'run7.py').write_text(s)
