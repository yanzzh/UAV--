"""Analyze complete topology blocks only, with paper-ready paired ablations."""
import csv,json,hashlib
from pathlib import Path
import numpy as np
dest=Path.home()/'Documents/ChatGPT/新毕业设计/论文实验数据'
dest.mkdir(exist_ok=True)
metrics='critical ordinary service_ms reject1 reject2 timeout1 timeout2 loss1 loss2 hops_exhausted1 hops_exhausted2'.split()
def vector(pair):
    a,b=pair
    other=[x['count']-sum(x[k] for k in ['ok','rejected','timeout','loss']) for x in pair]
    assert min(other)>=0
    return [100*x['ok']/x['count'] for x in pair]+[(a['service']+b['service'])/(a['count']+b['count'])]+[100*x[k]/x['count'] for k in ['rejected','timeout','loss'] for x in pair]+[100*k/x['count'] for x,k in zip(pair,other)]

def block(folder):
    meta=json.loads((folder/'protocol.json').read_text())
    arms=list(map(tuple,meta['arms']))
    samples=[]
    used=[]
    for seed in range(meta['start'],meta['start']+meta['count']):
        entry={}
        try:
            for c,p in meta['traffic']:
                for n in meta.get('nodes',[60,80]):
                    for r,s in arms:
                        reps=[]
                        for k in range(meta['reps']):
                            path=folder/f'{c}-{p}-{k}'/f'{n}_{seed}_{r}_{s}_{p}_2000.json'
                            pair=json.loads(path.read_text())
                            channel=int(np.random.SeedSequence([seed,n,k,606]).generate_state(1)[0])
                            for i,x in enumerate(pair,1):
                                assert [x[m] for m in ['seed','nodes','critical_period','period','route','sched','channel','flow']]==[seed,n,c,p,r,s,channel,i]
                                assert x['count']==len(range(0 if i==1 else 10,2000,c if i==1 else p))
                            reps.append(vector(pair))
                        entry[n,c,p,r,s]=np.mean(reps,0)
        except FileNotFoundError:continue
        samples.append(entry)
        used.append(seed)
    if not samples:return []
    m=len(samples)
    name=folder.name
    tmp=dest/(name+'.tmp')
    raw=dest/(name+'_means.csv')
    paired=dest/(name+'_effects.csv')
    lines=[f'## {name}　每规模 {m}/{meta["count"]} 张拓扑，每张 {meta["reps"]} 个信道','']
    if m<meta['count']:lines+=['该批仍在运行，仅供检查，不纳入最终推断。','']
    lines+=['|节点|周期 ms|实验组|参照|关键按时差及区间|普通按时差及区间|开销变化 %|关键拒绝差|普通拒绝差|关键超时差|普通超时差|','|---|---|---|---|---|---|---|---|---|---|---|']
    means=[];diffs=[]
    for key in samples[0]:
        n,c,p,r,s=key
        x=np.array([a[key] for a in samples])
        means.append([*key,m,meta['reps'],*x.mean(0).round(5)])
        if r=='ahead':continue
        if s=='fifo':
            refs=[('ahead','fifo')] if r=='budget' else [('budget','fifo'),('ahead','fifo')]
        else:
            refs=[(r,'fifo'),(r,'sustain')]
            if s=='sustain': refs+=[(r,'quota'),(r,'soft')]
            if s=='switchsoft': refs+=[(r,'soft')]
            if s=='fitcap':refs+=[(r,'fit'),(r,'caponly')]
            if s=='fit':refs+=[(r,'switchsoft')]
            if s=='window':refs+=[(r,'fitcap')]
            if s=='relief':refs+=[(r,'bypass')]
        for rr,ss in refs:
            if (r,s)==(rr,ss) or (rr,ss) not in arms:continue
            y=np.array([a[n,c,p,rr,ss] for a in samples])
            def effect(a,b):
                d=a-b
                d[...,2]=100*(a[...,2]/b[...,2]-1)
                return d
            d=effect(x.mean(0),y.mean(0))
            rng=np.random.default_rng(731)
            boots=[]
            for _ in range(20):
                idx=rng.integers(m,size=(1000,m))
                boots.append(effect(x[idx].mean(1),y[idx].mean(1)))
            lo,hi=np.percentile(np.concatenate(boots),[2.5,97.5],axis=0)
            diffs.append([*key,rr,ss,m,meta['reps'],*np.stack([d,lo,hi],1).round(5).ravel()])
            if r!='budget' and rr=='ahead':continue
            if s!='fifo' and ss=='sustain' and s not in ('meter','window','relief','fitcap','rescue'):continue
            line=[str(n),f'{c}/{p}',r if s=='fifo' else s,rr if s=='fifo' else ss]+[f'{d[i]:+.2f} [{lo[i]:.2f}, {hi[i]:.2f}]' for i in (0,1)]+[f'{v:+.2f}' for v in d[2:7]]
            lines.append('|'+'|'.join(line)+'|')
    for out,rows,header in [(raw,means,['n','reps']+metrics),(paired,diffs,['ref_route','ref_sched','n','reps']+[lab+end for lab in metrics[:2]+['service_pct']+metrics[3:] for end in ('','_lo','_hi')])]:
        with tmp.open('w') as f:
            w=csv.writer(f)
            w.writerow(['nodes','critical_period','normal_period','route','sched']+header)
            w.writerows(rows)
        tmp.replace(out)
    (dest/f'{name}_seeds.json').write_text(json.dumps(dict(folder=str(folder.resolve()),seeds=used,protocol=hashlib.sha256((folder/'protocol.json').read_bytes()).hexdigest()),indent=2))
    print(name,m,flush=True)
    return lines+['']
if __name__=='__main__':
    import sys
    names=sys.argv[1:] or ['v14paper','v14load']
    for name in names:
        folder=Path('runs')/name
        if not (folder/'protocol.json').exists():continue
        body=block(folder)
        if not body:continue
        lines=['# 配对消融结果','','路由对照固定 FIFO。调度对照固定预算感知 GNN-DDQN（budget）。按时率、拒绝率、超时率均按原始发包数计算，表中为实验组减参照组，单位为百分点。服务时间包括重传和失败，开销变化按每原始包服务时间均值之比计算。先按拓扑平均独立信道，再以拓扑为单位配对重采样 20000 次。区间为逐项 95% 百分位区间，未做多重比较调整。','']+body
        (dest/f'{name}.md').write_text('\n'.join(lines))
