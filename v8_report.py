"""Audit complete V8 blocks and add paired sustain vs soft effects."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

def audit(folder):
    meta=json.loads((folder/'protocol.json').read_text())
    for f,h in meta['sha256'].items():
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    groups={}
    for c,p in meta['traffic']:
        for n in (60,80):
            for r,q in meta['arms']:
                vals=[]
                for seed in range(meta['start'],meta['start']+meta['count']):
                    reps=[]
                    for k in range(meta['reps']):
                        path=folder/f'{c}-{p}-{k}'/f'{n}_{seed}_{r}_{q}_{p}_2000.json'
                        rows=json.loads(path.read_text())
                        channel=int(np.random.SeedSequence([seed,n,k,606]).generate_state(1)[0])
                        assert len(rows)==2
                        for i,x in enumerate(rows,1):
                            assert (x['nodes'],x['seed'],x['route'],x['sched'],x['flow'],x['channel'],x['period'],x['critical_period'])==(n,seed,r,q,i,channel,p,c)
                            assert x['count']==len(range(0 if i==1 else 10,2000,c if i==1 else p))
                            assert 0<=x['rejected']<=x['count']*dict(sustain=.05,quota=.1,switch=.1).get(q,0)
                        reps.append([100*x['ok']/x['count'] for x in rows]+[sum(x['service'] for x in rows)/sum(x['count'] for x in rows)]+[100*x['timeout']/x['count'] for x in rows])
                    vals.append(np.mean(reps,axis=0))
                groups[n,c,p,r,q]=np.array(vals)
    assert len(list(folder.glob('*/*.json')))==len(groups)*meta['count']*meta['reps']
    return groups

def table(folder):
    groups=audit(folder)
    lines=[f'## {folder.name}','','|节点|周期 ms|路由|调度|参照|关键流差及区间|普通流差及区间|开销增幅及区间 %|关键拒绝 %|普通拒绝 %|关键超时 %|普通超时 %|','|---|---|---|---|---|---|---|---|---|---|---|---|']
    with (folder/'rates.csv').open() as f:
        for a in csv.DictReader(f):
            n,c,p=[int(a[t]) for t in ['nodes','critical_period','normal_period']]
            r,q=a['route'],a['sched']
            if r=='ahead':continue
            x=groups[n,c,p,r,q]
            refs=[('ahead','fifo')] if q=='fifo' else [(r,'fifo')]
            if q=='rescue':refs.append((r,'sustain'))
            if q in ('rescue','sustain'):refs.extend([(r,'quota'),(r,'soft')])
            for rr,ss in refs:
                y=groups[n,c,p,rr,ss]
                idx=np.random.default_rng(731).integers(len(x),size=(20000,len(x)))
                def effect(u,v):
                    return np.concatenate([u[...,:2]-v[...,:2],100*(u[...,2:3]/v[...,2:3]-1)],axis=-1)
                d=effect(x.mean(0),y.mean(0))
                lo,hi=np.percentile(effect(x[idx].mean(1),y[idx].mean(1)),[2.5,97.5],axis=0)
                cells=[str(n),f'{c}/{p}',r,q,rr+' '+ss]+[f'{v:+.2f} [{l:.2f}, {h:.2f}]' for v,l,h in zip(d,lo,hi)]+[f'{float(a[t]):.2f}' for t in ('reject1','reject2','timeout1','timeout2')]
                lines.append('|'+'|'.join(cells)+'|')
    return lines+['']

if __name__=='__main__':
    lines=['# V8 双流路由和调度复验','','开发集各拓扑内先平均独立信道，再按拓扑配对自助抽样 20,000 次。按时率差为百分点，区间为逐项 95% 区间。资源开销为每原始包服务时间，含失败和重传。拒绝与超时列为当前方案绝对比例。','']
    for name in ['v8dev','v8check','v8load']:
        folder=Path('runs')/name
        if (folder/'effects.csv').exists():lines+=table(folder)
    if len(lines)>4:
        (Path.home()/'Documents/ChatGPT/新毕业设计/V8双流实验结果.md').write_text('\n'.join(lines))
