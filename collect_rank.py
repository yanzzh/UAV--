from run_dual import PROFILE, DualEnv, Packet, ConcurrentPacketSimulator, audit_case
from stage1_routing.dual_teacher import LabeledCollector as Collector
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np, random

def collect(seed):
    path=Path(f'runs/ddqn_rank/train/{seed}.npz')
    if path.exists() and path.with_suffix(".npy").exists():return
    random.seed(seed)
    np.random.seed(seed)
    e=DualEnv(dict(PROFILE,num_nodes=(60,80)[seed%2],max_link_attempts=2))
    e.reset()
    assert e._is_connected()
    policy=Collector(e,seed)
    packets=[Packet(f'{i}-{t}',i,e.source,e.destination,12000,d,priority=int(i==1),creation_time_ms=t+offset)
             for t in range(0,600,50) for i,d,offset in [(1,150.,0),(2,350.,10)]]
    r=ConcurrentPacketSimulator(e,lambda _:policy).run(packets)
    audit_case(r)
    policy.save(path,r)

if __name__=='__main__':
    Path('runs/ddqn_rank/train').mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(4) as pool:
        for i,_ in enumerate(pool.map(collect,range(82000,82192)),1):
            if i%16==0: print(i,flush=True)
