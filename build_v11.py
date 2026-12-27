"""Follow-up: packet-local loop history, without changing termination rules."""
from pathlib import Path
import json,hashlib
src=Path('runs/v10src')
out=Path('runs/v11src')
out.mkdir(exist_ok=True)
for f,h in json.loads(Path('runs/v10dev/protocol.json').read_text())['sha256'].items():
    if hashlib.sha256(Path(f).read_bytes()).hexdigest()!=h:raise RuntimeError(f)
s=(src/'sim10.py').read_text().replace('                env.spent_service_ms=',"""                env.route_history=tuple(s['path'])
                env.spent_service_ms=""")
(out/'sim11.py').write_text(s)
s=(src/'learning10.py').read_text().replace("        if method in ('hybrid','terminal'):", """        if method in ('memory','escape'):
            method='budget'
        if method in ('hybrid','terminal'):""")
s=s.replace('        chosen=int(ids[score.argmax()])',"""        if self.method in ('memory','escape'):
            history=self.e.route_history
            here=history[-1]
            # Penalize repeated directed edges, not ARQ attempts. Keep the
            # full baseline action mask, including fallback in cul-de-sacs.
            previous=[b for a,b in zip(history,history[1:]) if a==here]
            if previous:
                nodes=[self.e._cached_action_neighbors[i][0] for i in ids]
                repeats=np.array([previous.count(node) for node in nodes])
                score-=.68*np.minimum(repeats,3)
                if self.method=='escape':
                    # Prefer candidate relays with a fresh two-hop exit.
                    fresh=m[ids] & (z[ids,:,6]==0.)
                    score+=.24*fresh.any(1)
                    score-=.24*np.array([node in self.e.visited for node in nodes])
        chosen=int(ids[score.argmax()])""")
(out/'learning11.py').write_text(s)
s=(src/'run10.py').read_text().replace('learning10','learning11').replace('sim10','sim11').replace("'hybrid','terminal'","'hybrid','terminal','memory','escape'")
s=s.replace('        records.append(dict(nodes=',"""        repeated=0
        spent=0.
        for packet in a:
            seen=set()
            for link in packet['trace']:
                edge=(link['sender'],link['receiver'])
                if link['link_attempt_index']==1:
                    duplicate=edge in seen
                    seen.add(edge)
                    repeated+=int(duplicate)
                if duplicate:spent+=link['end_ms']-link['start_ms']
        records.append(dict(repeated=repeated,repeated_ms=spent,
            max_hops=sum(p['reason']=='max_hops' for p in a),nodes=""")
(out/'run11.py').write_text(s)
