"""Double DQN with auxiliary all-action service-regret distillation."""
import copy, json, argparse
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from stage1_routing.dual_ddqn import GraphQ,double_target

ROOT=Path(__file__).resolve().parent/'runs/ddqn_rank'

def load():
    # Preallocate to avoid a second copy of the experience buffer.
    total=sum(len(np.load(ROOT/f'train/{s}.npy',mmap_mode='r')) for s in range(82000,82192))
    data={}
    j=0
    for s in range(82000,82192):
        labels=np.load(ROOT/f'train/{s}.npy')
        with np.load(ROOT/f'train/{s}.npz') as f:
            for k in list(f)+['regret']:
                arr=labels if k=='regret' else f[k]
                if k not in data:
                    data[k]=torch.empty((total,*arr.shape[1:]),dtype=torch.bool if arr.dtype==bool else torch.float32)
                assert len(arr)==len(labels)
                data[k][j:j+len(labels)]=torch.from_numpy(arr)
        j+=len(labels)
    return data


def train(d,seed,steps):
    torch.manual_seed(seed)
    net=GraphQ()
    target=copy.deepcopy(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    a=d['a'].long()
    idx=torch.arange(len(a))
    x=d['x'][idx,a]
    assert d['mask'][idx,a].all() and not d['more'][-1]
    reward=(d['progress']/130-d['dt'])/100-.006*d['cost']-.003*(d['dt']-d['cost']).clamp_min(0)
    reward+=(~d['more'])*(2*d['ok']-1)*(.8+.3*x[:,11])
    j=idx.clone()
    ret=torch.zeros_like(reward)
    discount=torch.ones_like(reward)
    for _ in range(3):
        ret+=discount*reward[j]
        discount*=.985*d['more'][j]
        j=(j+1).clamp_max(len(a)-1)
    history=[]
    for step in range(1,steps+1):
        i=torch.randint(len(a),(48,))
        b=j[i]
        future=double_target(net,target,[d[k][b] for k in ('x','z','adj')],d['mask'][b])
        y=(ret[i]+discount[i]*future).clamp(-4,2)
        q,reg,logit=net(*(d[k][i] for k in ('x','z','adj'))).unbind(-1)
        action=a[i,None]
        td=F.smooth_l1_loss(q.gather(1,action).flatten(),y)
        valid=d['mask'][i]
        # Label is excess cost relative to the best feasible local action, in ms.
        oracle=d['regret'][i]
        weights=F.softmax((-oracle/4).masked_fill(~valid,-1e5),1)
        ranking=-(weights*F.log_softmax((q/.20).masked_fill(~valid,-1e5),1)).sum(1).mean()
        loss=td+.25*ranking+.4*F.smooth_l1_loss(reg[valid],oracle[valid]/12)
        loss+=.08*F.binary_cross_entropy_with_logits(logit.gather(1,action).flatten(),d['ok'][i])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        with torch.no_grad():
            for u,v in zip(target.parameters(),net.parameters()):
                u.lerp_(v,.02)
        if step%500==0:
            history.append([step,td.item(),ranking.item(),loss.item()])
            print(seed,history[-1],flush=True)
    out=ROOT/f'rank{seed}'
    torch.save(net.state_dict(),out.with_suffix('.pt'))
    out.with_suffix('.json').write_text(json.dumps(dict(seed=seed,steps=steps,transitions=len(a),
        train=[82000,82191],trace=history),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45])
    p.add_argument('--steps',type=int,default=2000)
    args=p.parse_args()
    torch.set_num_threads(1)
    data=load()
    for s in args.seeds: train(data,s,args.steps)
