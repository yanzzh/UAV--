"""Populate missing controls from finished V8 files as the earlier run progresses."""
from pathlib import Path
import time,json,os
a,b=Path('runs/v8dev'),Path('runs/v9dev')
ma,mb=[json.loads((x/'protocol.json').read_text()) for x in (a,b)]
assert all(ma[k]==mb[k] for k in ('start','count','traffic','reps'))
assert all(x in mb['arms'] for x in ma['arms'])
for _ in range(150):
    paths=list(a.glob('*/*.json'))
    for src in paths:
        dest=b/src.relative_to(a)
        if not dest.exists():
            tmp=dest.with_suffix('.cache')
            tmp.write_bytes(src.read_bytes())
            try:os.link(tmp,dest)
            except FileExistsError:pass
            tmp.unlink()
    if len(paths)==720:
        assert all(src.read_bytes()==(b/src.relative_to(a)).read_bytes() for src in paths)
        print('720 control cases verified')
        break
    time.sleep(12)
