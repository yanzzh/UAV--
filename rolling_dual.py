"""Interim descriptive summaries. Only use complete topology blocks across traffic splits."""
from pathlib import Path
import numpy as np,json,datetime
def block(path):
    meta=json.loads((path/'protocol.json').read_text())
    arms=[tuple(a) for a in meta['arms']]
    ns=meta.get('nodes',[60,80])
    splits=meta['traffic']
    if path.name.endswith('load'):
        splits=[s for s in splits if 25 in s]
    nodes=[]
    for seed in range(meta['start'],meta['start']+meta['count']):
        values=[]
        try:
            for n in ns:
                for c,p in splits:
                    for r,s in arms:
                        for k in range(meta['reps']):
                            a,b=json.loads((path/f'{c}-{p}-{k}/{n}_{seed}_{r}_{s}_{p}_2000.json').read_text())
                            channel=int(np.random.SeedSequence([seed,n,k,606]).generate_state(1)[0])
                            assert all(x['channel']==channel and x['critical_period']==c for x in (a,b))
                            values.append([100*x[key]/x['count'] for key in ('ok','rejected','timeout','loss') for x in (a,b)]+[(a['service']+b['service'])/(a['count']+b['count']),a.get('bypass_probes',0),a.get('filled_gaps',0)])
        except FileNotFoundError:continue
        nodes.append(np.asarray(values).reshape(len(ns),len(splits),len(arms),meta['reps'],11))
    rows=[f'## {path.name} 每种规模已配齐 {len(nodes)} / {meta["count"]} 张拓扑，每张 {meta["reps"]} 个信道','']
    if not nodes:return rows
    rows+=['|节点|周期 ms|路由|调度|参照|关键按时差|普通按时差|开销差 %|关键拒绝差|普通拒绝差|关键超时差|普通超时差|关键链路失败差|普通链路失败差|成功利用空档 / 试探|','|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for n,by_n in zip(ns,np.stack(nodes).mean(0)):
        for (c,p),by_p in zip(splits,by_n):
            means=dict(zip(arms,by_p.mean(1)))
            for (r,s),x in means.items():
                if r=='ahead':continue
                ref=('ahead','fifo') if s=='fifo' else (r,'sustain')
                if ref==(r,s):continue
                y=means[ref]
                d=x-y
                calls=round(x[-2]*len(nodes)*meta['reps'])
                hits=round(x[-1]*len(nodes)*meta['reps'])
                probe=f'{hits}/{calls}' if s in ('fit','fitcap') else '—'
                cells=[str(n),f'{c}/{p}',r,s,' '.join(ref),*[f'{v:+.2f}' for v in [*d[:2],100*(x[8]/y[8]-1),*d[2:8]]],probe]
                rows.append('|'+'|'.join(cells)+'|')
    return rows+['']
if __name__=='__main__':
    lines=['# 在跑批次的完整配对预览','',datetime.datetime.now().strftime('%Y-%m-%d %H:%M 本地时间'),'',
           '仅纳入所有方案、节点规模、信道和所列周期都已跑完的拓扑。变负载批次仅列每秒 60 包的两种构成。按时、拒绝、超时、链路失败均为百分点差，开销为每原始包服务时间相对变化。按时率差为正表示改善，其他差值为负表示下降。表内样本可能很少，不能据此判断统计显著性或调整已冻结的选型。V12 仅记录试探次数，V13 增加了实际发出次数。','']
    for name in ('v9load','v10check','v12dev','v13dev'):
        if Path('runs',name,'protocol.json').exists():lines+=block(Path('runs',name))
    dest=Path.home()/'Documents/ChatGPT/新毕业设计/在跑批次配对预览.md'
    dest.write_text('\n'.join(lines))
