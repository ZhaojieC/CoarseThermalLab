"""Exploratory replication, no tuning."""
from audit_gate import (GAP, channel, sim, observation, gate, phase, truth,
                        interval, tail, anchor, BETAS, EDGES)
from study import save, STARTS, GRID
from systems import bridge, sample_bits, recursion, geometry, radial, chain, terminal
from tilt import Spectrum, Query, weights
from scipy.integrate import quad
from scipy.special import softmax
import numpy as np


def predictions(x,e,mask,levels,targets,truths,rep,kind,out):
    for method in ['Spectrum','Query']:
        nets=[Spectrum(x,e,levels=levels,seed=s,maxiter=600) if method=='Spectrum'
              else Query(x,e,s,GRID,maxiter=600) for s in STARTS]
        for beta,d,p in zip(targets[0],targets[1],truths):
            pred=np.mean([softmax(m.logfactor(x,d))@mask for m in nets])
            out.append(dict(system=kind,seed=rep,method=method,beta=beta,truth=p,
                            pred=pred,error=abs(pred-p),
                            cap=sum(m.net.status!=0 for m in nets)))


def length_reference(length,beta):
    def f(r):
        return (r*r*np.exp(-beta*(r*r/(2*length)+terminal(r)))*
                (1+np.expm1((1-beta)*GAP)*phase(r,'switch')))
    return quad(f,0,3)[0]/quad(f,0,np.inf)[0]


def main():
    out,cal,audit=[],[],[]
    n=4096
    for rep in range(6):
        seed=9000+rep
        bits=sample_bits(16,.6,1,n,np.random.default_rng(seed))
        e=bits.sum(1)+np.abs(np.diff(bits,axis=1)).sum(1)
        x=geometry(bits[:,::2])
        predictions(x,e,x[:,0]>=3,np.unique(chain()[0]),([.2,1.2],[-.4,.6]),
                    [recursion(16,b,1)[3:].sum() for b in (.2,1.2)],seed,'bend1',out)
        _,r,e=bridge(16,1,n,np.random.default_rng(seed+60000))
        predictions(np.column_stack([r,r*r,terminal(r)]),e,r<3,None,
                    ([.55,1.55],[-.45,.55]),
                    [sum(radial(16,b,EDGES)[:3]) for b in (.55,1.55)],seed,'bridge',out)

    chan=channel()
    for rep in range(24):
        seed=12000+rep
        r,e=sim(seed,n,'switch')
        y=observation(r,e)
        rc,ec=sim(seed+20000,8192,'switch')
        rr,ee=sim(seed+40000,8192,'switch')
        rc,ec=np.r_[rc,rr],np.r_[ec,ee]
        yc=observation(rc,ec)
        runs=[]
        for length in [8,16,32]:
            rng=np.random.default_rng(72000+length*100+rep)
            _,rs,es=bridge(length,1.,n,rng)
            es+=GAP*(rng.random(n)<phase(rs,'switch'))
            runs.append((rs,es))
        joined=np.concatenate([rc]+[z[0] for z in runs])
        def fit(x,cap):
            return [gate(r,y,x,chan,'Tanh',s,cap) for s in STARTS]
        pilots=np.mean([v for v,_ in fit(joined,160)],axis=0)
        if rep<6:
            z=fit(r,600)
            for beta in [.55,1.55]:
                d=beta-1
                w=np.exp(-d*anchor(r))*(1+np.expm1(-d*GAP)*np.mean([a for a,_ in z],axis=0))
                p=sum(truth(beta,'switch')[:3])
                pred=w[r<3].sum()/w.sum()
                out.append(dict(system='switch',seed=seed,method='Tanh',beta=beta,
                                truth=p,pred=pred,error=abs(pred-p),cap=sum(b!=0 for _,b in z)))
        for beta in BETAS:
            p=sum(truth(beta,'switch')[:3])
            for method,t in [('Tanh',pilots[:len(rc)]),('Half',np.full(len(rc),.5))]:
                lo,hi=interval(rc,yc,t,beta,chan,tail(beta))
                cal.append(dict(seed=seed,beta=beta,method=method,lo=lo,hi=hi,
                                truth=p,width=hi-lo,covers=int(lo<=p<=hi),accepts=int(hi-lo<=.1)))
        for length,(rs,es),t in zip([8,16,32],runs,np.split(pilots[len(rc):],3)):
            for beta in [.55,1.55]:
                d=beta-1
                p=length_reference(length,beta)
                for method,z in [('Direct',None),('Tanh',t),('Oracle',phase(rs,'switch'))]:
                    w=weights(es,d)[0] if z is None else softmax(
                        -d*(rs**2/(2*length)+terminal(rs))+np.log1p(np.expm1(-d*GAP)*z))
                    val=w[rs<3].sum()
                    audit.append(dict(seed=seed,bonds=length,beta=beta,method=method,
                                      truth=p,pred=val,error=abs(val-p),ess=1/(n*(w@w))))
    save('optimizer',out)
    save('larger_cal',cal)
    save('lengths',audit)


if __name__=='__main__':
    main()
