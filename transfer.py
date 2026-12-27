"""One independent estimated-channel experiment. No target observations in fits."""
import numpy as np
from scipy.special import softmax
from scipy.stats import t as student
from audit_gate import (sim, channel, observation, CUTS, anchor, GAP, phase,
                        gate, STARTS, BETAS, truth, inverse)
from study import save


def generate(seed):
    # Simulator only. The estimator receives pairs and conditional residual bins.
    r,e=sim(seed,4608,'switch')
    rng=np.random.default_rng(seed+80000)
    e+=9*(rng.random(len(r))<.27)
    rng=np.random.default_rng(seed+90000)
    control=rng.gamma(22.5,1,(2,256))+9*(rng.random((2,256))<.27)
    control[1]+=GAP
    lab=np.searchsorted(CUTS[1:-1],control,side='right')
    return r,e,lab


def estimate(lab):
    counts=np.array([np.bincount(row,minlength=len(CUTS)-1) for row in lab])
    return (counts+.5)/(counts.sum(1,keepdims=True)+counts.shape[1]*.5)


def learn(r,e,lab):
    y=observation(r,e)
    f=estimate(lab)
    models={}
    for name in ['Tanh','Cubic','Binned','OldChannel']:
        method='Tanh' if name=='OldChannel' else name
        chan=channel() if name=='OldChannel' else f
        fits=[gate(r,y,r,chan,method,s) for s in
              (STARTS if method=='Tanh' else [200])]
        models[name]=(np.mean([a for a,_ in fits],axis=0),
                      sum(s!=0 for _,s in fits))
    models['Signed']=(inverse(f,np.array([.5]))[0,y],0)
    return models,f


def run():
    rows=[]
    for seed in range(18000,18024):
        allr,alle,lab=generate(seed)
        r,e=allr[:4096],alle[:4096]
        models,f=learn(r,e,lab)
        models['Oracle']=(phase(r,'switch'),0)
        sep=.5*np.abs(f[0]-f[1]).sum()
        for beta in BETAS:
            d=beta-1
            target=truth(beta,'switch')
            prob=sum(target[:3])
            for name in list(models)+['Direct','DirectPlus']:
                status=0
                if name in models:
                    z,status=models[name]
                    w=np.exp(-d*anchor(r))*(1+np.expm1(-d*GAP)*z)
                    radius=r
                else:
                    radius,eng=(r,e) if name=='Direct' else (allr,alle)
                    w=softmax(-d*eng)
                contact=w[radius<3].sum()
                other=w[radius>=3].sum()
                invalid=int(min(contact,other)<0 or contact+other<=0)
                if contact+other<=0:
                    raise ArithmeticError('Signed denominator failure')
                pred=contact/(contact+other)
                bins=np.minimum(radius.astype(int),12)
                hist=np.bincount(bins,w,minlength=13)/w.sum()
                tv='' if name=='Signed' else .5*abs(hist-target).sum()
                if name!='Signed':
                    assert not invalid
                rows.append(dict(seed=seed,beta=beta,method=name,truth=prob,
                                 pred=pred,error=abs(np.clip(pred,0,1)-prob),tv=tv,
                                 invalid=invalid,channel_tv=sep,cap=status))
    save('transfer',rows)
    import pandas as pd
    a=pd.DataFrame(rows)
    a['tv']=pd.to_numeric(a.tv)
    a['pass05']=a.error<=.05
    assert len(a)==24*4*8
    stats=a.groupby(['beta','method'],as_index=False).agg(
        mae=('error','mean'),se=('error','sem'),tv=('tv','mean'),
        pass05=('pass05','sum'),invalid=('invalid','sum'),
        separation=('channel_tv','mean'),caps=('cap','sum'))
    stats.to_csv('results/transfer_means.csv',index=False)
    diffs=[]
    for beta,g in a.groupby('beta'):
        v=g.pivot(index='seed',columns='method',values='error')
        for name in v.columns:
            if name=='Tanh': continue
            z=v.Tanh-v[name]
            h=student.ppf(.975,23)*z.sem()
            diffs.append(dict(beta=beta,other=name,diff=z.mean(),low=z.mean()-h,
                              high=z.mean()+h,wins=int((z<0).sum())))
    save('transfer_paired',diffs)


if __name__=='__main__':
    run()
