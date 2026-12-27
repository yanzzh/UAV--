"""Publish only complete blocks. Incomplete jobs remain visible with counts."""
from pathlib import Path
import csv,json
from v6_stats import summarize

def report():
    lines=['# 双流竞争实验进度与结果','',
        '本表只收录完整批次，均为开发集。两类流分别为关键流和普通流。按拓扑先平均信道重复，再对拓扑做 20,000 次配对自助抽样。区间为逐项 95% 区间，未做多重比较校正。','',
        '开销为总链路服务时间除以全部原始包数，含失败和重传。增幅按两组均值之比计算。表中按时率和主动拒绝率的变化单位为百分点。','']
    for name,expected,reps in [('v6screen',216,1),('v6base',384,3),('v6load',1152,3),('v6margin',384,3)]:
        folder=Path('runs')/name
        count=len(list(folder.glob('*/*.json')))
        lines.extend([f'## {name} 已完成 {count} / {expected}',''])
        if count!=expected:continue
        summarize(folder,reps)
        def read(f):
            with (folder/f).open() as fh:return list(csv.DictReader(fh))
        rows=read('effects.csv')
        assert all(int(a['n'])==(12 if reps==1 else 16) for a in rows)
        lines+=['|节点|周期 ms|方案|参照|关键流差及区间|普通流差及区间|开销增幅及区间 %|拒绝变化 关键 / 普通|',
                '|---|---|---|---|---|---|---|---|']
        for a in rows:
            def ci(x,l,h):
                return f"{float(a[x]):+.2f} [{float(a[l]):.2f}, {float(a[h]):.2f}]"
            lines.append('|'+ '|'.join([a['nodes'],a['critical_period']+'/'+a['normal_period'],a['route']+' '+a['sched'],a['ref'],ci('critical_pp','lo','hi'),ci('normal_pp','lo2','hi2'),ci('cost_pct','cost_lo','cost_hi'),a['reject1_pp']+' / '+a['reject2_pp']])+'|')
        lines+=['','|节点|周期 ms|方案|关键按时 %|普通按时 %|每原始包 ms|每按时包 ms|关键拒绝 %|普通拒绝 %|关键超时 %|普通超时 %|',
                '|---|---|---|---|---|---|---|---|---|---|---|']
        for a in read('rates.csv'):
            lines.append('|'+ '|'.join([a['nodes'],a['critical_period']+'/'+a['normal_period'],a['route']+' '+a['sched']]+[f'{float(a[k]):.2f}' if a[k] else '—' for k in 'critical normal ms ms_success reject1 reject2 timeout1 timeout2'.split()])+'|')
        lines.append('')
    return '\n'.join(lines)
if __name__=='__main__':
    target=Path.home()/'Documents/ChatGPT/新毕业设计/V6双流实验结果.md'
    tmp=target.with_suffix('.tmp')
    tmp.write_text(report())
    tmp.replace(target)
