"""Offline three-step Double DQN, with empirical time and success auxiliaries."""
from pathlib import Path
import copy,json,argparse
import numpy as np
import torch
from torch.nn import functional as F
from stage1_routing.dual_ddqn import GraphQ,double_target

ROOT=Path(__file__).resolve().parent/'runs/ddqn_dual'

def load():
    chunks=[]
    for s in range(81000,81128):
        with np.load(ROOT/f'train/{s}.npz') as r:
            chunks.append({k:r[k] for k in r})
    data={k:torch.from_numpy(np.concatenate([r[k] for r in chunks])) for k in chunks[0]}
    for k,v in data.items():
        if v.dtype==torch.float64:data[k]=v.float()
    return data

def train(d,seed,steps,variant):
    torch.manual_seed(seed)
    net=GraphQ()
    target=copy.deepcopy(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015)
    a=d['a'].long()
    idx=torch.arange(len(a))
    x=d['x'][idx,a]
    assert d['mask'][idx,a].all() and not d['more'][-1]
    # ARQ attempts belong to the action that initiated service, not separate decisions.
    priority=x[:,11]
    end=~d['more']
    rate=130.
    reward=((d['progress']/rate-d['dt'])/100-.002*d['cost']+
            end*(2*d['ok']-1)*(.8+.3*priority))
    if variant=='cost':
        reward=reward-.004*d['cost']-.003*(d['dt']-d['cost']).clamp_min(0)
    # Time to termination (including censored timeouts), relative to geometric reference.
    time_label=(d['remaining']-x[:,9]*12000/rate)/100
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
        mask=d['mask'][b]
        # Restrict bootstrapping to actions near the replay policy's support.
        rank=d['x'][b,:,7].masked_fill(~mask,-1e5)
        best=rank.amax(1,keepdim=True)
        mask=mask & (rank>=torch.minimum(best,.45*best))
        future=double_target(net,target,[d[k][b] for k in ('x','z','adj')],mask)
        y=(ret[i]+discount[i]*future).clamp(-4,2)
        q,t,s=net(*(d[k][i,a[i]] for k in ('x','z','adj'))).unbind(-1)
        td=F.smooth_l1_loss(q,y)
        loss=td+.4*F.smooth_l1_loss(t,time_label[i])+.1*F.binary_cross_entropy_with_logits(s,d['ok'][i])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        with torch.no_grad():
            for u,v in zip(target.parameters(),net.parameters()):
                u.lerp_(v,.02)
        if step%250==0:
            history.append([step,td.item(),loss.item(),q.mean().item()])
            print(seed,history[-1],flush=True)
    out=ROOT/f'{variant}{seed}'
    torch.save(net.state_dict(),out.with_suffix('.pt'))
    out.with_suffix('.json').write_text(json.dumps(dict(seed=seed,steps=steps,variant=variant,
        transitions=len(a),train=[81000,81127],trace=history),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44,45])
    p.add_argument('--steps',type=int,default=1500)
    p.add_argument('--variant',choices=['base','cost'],default='base')
    args=p.parse_args()
    torch.set_num_threads(1)
    d=load()
    for seed in args.seeds:train(d,seed,args.steps,args.variant)
