"""Audit all topology pairs and report both timeout and rejection effects."""
from pathlib import Path
import numpy as np,json,csv
from v8_report import audit
def analyze(folder):
    groups=audit(folder)
    spec=json.loads((folder/'protocol.json').read_text())
    lines=[f'## {folder.name}','','每个节点规模含 %d 张拓扑，每张重复 %d 次信道。'%(spec['count'],spec['reps']),'',
    '|节点|周期 ms|路由|调度|参照|关键按时|普通按时|开销 %|关键拒绝|普通拒绝|关键超时|普通超时|',
    '|---|---|---|---|---|---|---|---|---|---|---|---|']
    with (folder/'paired_qos.csv').open('w') as fh:
        w=csv.writer(fh)
        metrics='critical normal cost reject1 reject2 timeout1 timeout2'.split()
        w.writerow(['nodes','critical_period','normal_period','route','sched','reference']+[key+suffix for key in metrics for suffix in ('','_lo','_hi')])
        for (n,c,p,r,s),v in groups.items():
            if r=='ahead':continue
            refs=[('ahead','fifo')] if s=='fifo' else [(r,'fifo')]
            if s in ('balance','drain','rescue','sustain'):
                refs.extend((r,q) for q in ('sustain','quota','soft','rescue') if q!=s and (n,c,p,r,q) in groups)
            def rejected(route,sched):
                rows=[]
                for t in range(spec['start'],spec['start']+spec['count']):
                    values=[]
                    for k in range(spec['reps']):
                        a=json.loads((folder/f'{c}-{p}-{k}'/f'{n}_{t}_{route}_{sched}_{p}_2000.json').read_text())
                        values.append([100*x['rejected']/x['count'] for x in a])
                    rows.append(np.mean(values,0))
                return np.array(rows)
            x=np.column_stack([v[:,:3],rejected(r,s),v[:,3:]])
            for rr,ss in refs:
                ref=groups[n,c,p,rr,ss]
                y=np.column_stack([ref[:,:3],rejected(rr,ss),ref[:,3:]])
                idx=np.random.default_rng(731).integers(len(x),size=(20000,len(x)))
                def diff(a,b):
                    d=a-b
                    d[...,2]=100*(a[...,2]/b[...,2]-1)
                    return d
                m=diff(x.mean(0),y.mean(0))
                lo,hi=np.percentile(diff(x[idx].mean(1),y[idx].mean(1)),[2.5,97.5],axis=0)
                w.writerow([n,c,p,r,s,rr+'_'+ss,*np.stack([m,lo,hi],1).round(5).ravel()])
                if ss in ('fifo','sustain'):
                    cells=[str(n),f'{c}/{p}',r,s,rr+' '+ss]+[f'{d:+.2f} [{l:.2f}, {h:.2f}]' for d,l,h in zip(m,lo,hi)]
                    lines.append('|'+'|'.join(cells)+'|')
    return lines+['']
if __name__=='__main__':
    lines=['# 双流实验 V9 配对差值','','每张拓扑先平均各信道。表内为相对参照的差及逐项 95% 配对自助区间，未作多重比较校正。按时率、拒绝率和超时率均使用原始发包数，变化单位为百分点。开销为每原始包服务时间均值的相对变化。拒绝率和超时率负值表示降低。完整对照见 paired_qos.csv。','']
    for name in ['v9dev','v9check','v9load']:
        folder=Path('runs')/name
        if (folder/'effects.csv').exists():
            lines+=analyze(folder)
    if len(lines)>4:(Path.home()/'Documents/ChatGPT/新毕业设计/V9双流实验结果.md').write_text('\n'.join(lines))
