"""Local two-hop action graph for the dual traffic DDQN."""
import numpy as np
from .dual_policy import DualPolicy


def graph(e, obs, scores):
    """Action nodes receive messages from their outgoing edges to local relays."""
    mask = obs['candidate_mask'].astype(bool)
    ids = obs['candidate_node_indices'].clip(min=0)
    nf = obs['node_features']
    d = nf[:,5] * (e.area_size*np.sqrt(2))
    rem = e.deadline-e.accumulated_delay
    edge = obs['edge_features']
    first = edge[0,ids]
    m = obs['edge_mask'][ids].astype(bool)
    m[:,0] = False
    m[~mask] = False
    t = first[:,1]*e.deadline
    q = nf[:,4]*e.queue_state_norm
    busy = nf[:,12]*e.deadline
    c = t*(2-first[:,2])+busy[ids]+8*q[ids]
    via = edge[ids]
    t2 = via[:,:,1]*e.deadline
    total = c[:,None]+t2*(2-via[:,:,2])+8*q+np.maximum(0,busy-c[:,None])
    eff = (d[0]-d)/np.maximum(total,1)
    succ = np.stack(np.broadcast_arrays((d[ids,None]-d)/2000, t2/12, (1-via[:,:,2])*10,
            q,busy/12,nf[:,8],nf[:,7],eff/150,(d[0]-d)/2000),axis=-1)
    speed = np.zeros(len(ids))
    for v,_,neg in scores:
        speed[-neg] = v
    own = np.column_stack(np.broadcast_arrays((d[0]-d[ids])/2000,t/12,(1-first[:,2])*10,
            q[ids],busy[ids]/12,nf[ids,8],nf[ids,7],speed/150,(d[0]-d[ids])/np.maximum(c,1)/150,
            d[0]/12000,rem/200,float(e.current_packet.priority),d[0]/max(rem,1)/150,
            (rem-d[0]/130)/100,m.sum(1)/8))
    return (np.clip(own,-4,4).astype('f'),np.clip(succ,-4,4).astype('f'),m,mask)


class Collector(DualPolicy):
    def __init__(self,e,seed):
        super().__init__(e,'ahead')
        self.rng=np.random.default_rng(seed)
        self.records={}

    def select_action(self,obs,training=False):
        action=super().select_action(obs)
        e=self.e
        if self.rng.random()<.22:
            candidates=[-a for v,p,a in self.choices if v>=max(0,.45*max(self.choices)[0])]
            if candidates:
                action=int(self.rng.choice(candidates))
        self.records.setdefault(e.current_packet_id,[]).append(
            (e.simulation_time_ms,action,graph(e,obs,self.choices),e._get_distance(e.current_node,e.destination)))
        return action

    def save(self,path,result):
        rows=[]
        for p in result['packets']:
            events=self.records.get(p['packet_id'],[])
            end=p['creation_time_ms']+p['total_delay_ms']
            service=0.
            for j,(now,act,g,dist) in enumerate(events):
                nxt=j+1<len(events)
                until=events[j+1][0] if nxt else end
                cost=sum(s['end_ms']-s['start_ms'] for s in p['trace'] if now<=s['start_ms']<until)
                service+=cost
                next_d=events[j+1][3] if nxt else (0 if p['on_time'] else dist)
                rows.append((*g,act,nxt,until-now,cost,dist-next_d,float(p['on_time']),end-now))
            assert abs(service-sum(s['end_ms']-s['start_ms'] for s in p['trace']))<1e-5
        np.savez_compressed(path,**{name:np.asarray(col) for name,col in zip(
            'x z adj mask a more dt cost progress ok remaining'.split(),zip(*rows))})


class Learned(DualPolicy):
    def __init__(self,e,nets,method):
        super().__init__(e,'ahead')
        self.nets=nets
        self.method=method
        self.calls=self.changed=0

    def select_action(self,obs,training=False):
        import torch
        base=super().select_action(obs)
        self.calls+=1
        best=max(self.choices)[0]
        if best<=0:return base
        valid=[-a for v,_,a in self.choices if v>=.45*best]
        if len(valid)<2:return base
        if self.method=='adaptive':
            # Preserve the baseline on uncongested, comfortably feasible hops.
            e=self.e
            rx=e._cached_action_neighbors[base][0]
            needed=e._get_distance(e.current_node,e.destination)/max(e.deadline-e.accumulated_delay,1.)
            if e.node_busy_remaining_ms[rx]<=0 and e.node_queue[rx]==0 and best>=needed:
                return base
        x,z,m,_=graph(self.e,obs,self.choices)
        with torch.inference_mode():
            batch=[torch.from_numpy(t[valid]) for t in (x,z,m)]
            pred=torch.stack([net(*batch) for net in self.nets]).mean(0).numpy()
        value=pred[:,0]-.35*pred[:,1]+.12*pred[:,2]
        if self.method=='pure':
            value=pred[:,0]
        else:
            # Conservative residual over local speed, on the replay support.
            value+=x[valid,7]*(1.0 if self.method=='blend' else 2.5)
        chosen=valid[int(value.argmax())]
        self.changed+=int(chosen!=base)
        return chosen


class Ranked(DualPolicy):
    """All actions are scored by local GraphQ; no training labels at inference."""
    def __init__(self,env,nets,method):
        super().__init__(env,'ahead')
        self.nets=nets
        self.method=method
        self.calls=self.changed=0

    def select_action(self,obs,training=False):
        import torch
        base=super().select_action(obs)
        self.calls+=1
        ids=np.flatnonzero(obs['candidate_mask'])
        if len(ids)<2:
            return base
        x,z,m,_=graph(self.e,obs,self.choices)
        with torch.inference_mode():
            batch=[torch.from_numpy(t[ids]) for t in (x,z,m)]
            preds=torch.stack([net(*batch) for net in self.nets]).numpy()
        q,reg,success=preds.mean(0).T
        score=q-.35*reg+.06*success
        if self.method != 'rank':
            score+=.85*x[ids,7]
        if self.method=='lean':
            # Service surplus relative to the same progress at 150 m/ms.
            expected=12*x[ids,1]*(1+.1*x[ids,2])
            movement=np.maximum(0,2000*x[ids,0])
            score-=.035*np.clip(expected-movement/150,-4,16)
        method=self.method
        if method=='split':
            method='rankmix' if self.e.current_packet.priority else 'bound'
        if method=='price':
            method='mild' if self.e.current_packet.priority else 'regular'
        if method in ('frugal','bound','tight','mild','regular'):
            # Limit the departure from the best load-aware speed, with
            # a per-hop price on airtime relative to forward progress.
            speed=x[ids,7]
            surplus=12*x[ids,1]*(1+.1*x[ids,2])-2000*x[ids,0]/130
            floor,price={'frugal':(.70,.018),'bound':(.85,.01),'tight':(.93,.006),
                         'mild':(.20,.009),'regular':(.35,.027)}[method]
            score-=price*np.clip(surplus,-5,16)
            if speed.max()>0:
                score[speed<floor*speed.max()]=-np.inf
        if method in ('margin','economy'):
            # Default to the reference action when the learned advantage
            # cannot cover disagreement or extra local service.
            airtime=12*x[ids,1]*(1+.1*x[ids,2])
            j=int(np.flatnonzero(ids==base)[0])
            values=preds[:,:,0]-.35*preds[:,:,1]+.06*preds[:,:,2]
            uncertainty=(values-values[:,j:j+1]).std(0)
            score-=.5*uncertainty
            score-=.04*np.maximum(airtime-airtime[j],0.)
            score[j]+=.09 if method=='margin' else .23
        chosen=int(ids[score.argmax()])
        self.changed+=int(chosen!=base)
        return chosen
