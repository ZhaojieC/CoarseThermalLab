"""Paired equilibrium experiments. Run from this directory."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.special import softmax
from systems import (chain, sample_bits, recursion, geometry, bridge, radial,
                     terminal)
from tilt import Spectrum, Query, weights
from lesson import bounded_energy_bounds

RESULTS = Path('results')
RESULTS.mkdir(exist_ok=True)
GRID = [-.50,-.25,0.,.25,.50,.75]
STARTS = [200,201]


def save(name, rows):
    with (RESULTS / (name+'.csv')).open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def contrast(a, b):
    return a/(a+b) if a+b else np.nan


def ratio_interval(a,b,c,d):
    return contrast(a,d), contrast(b,c)


def assign(score, event, cells=4):
    """Uniform over distinct coarse configurations. Keep identical scores together."""
    cut = np.zeros(len(score),int)
    for side in [0,1]:
        z = event==side
        v = score[z]
        # Midranks map equal predictions to the same bin.
        a = np.sort(v)
        rank = (np.searchsorted(a,v)+np.searchsorted(a,v,'right'))/2
        cut[z] = side*cells+np.floor(cells*rank/len(v)).astype(int)
    assert np.array_equal(cut>=cells,event) and cut.max()<2*cells
    return cut


def intervals(cells, event, x, energy, ref, d, local=False):
    """Population two-moment envelopes. local=True is an oracle support diagnostic."""
    bounds = np.zeros((2,2))
    for c in np.unique(cells):
        idx = cells[x]==c
        a,b = (energy[idx].min(), energy[idx].max()) if local else (0,energy.max())
        w = ref[idx]
        p = w.sum()
        y = energy[idx].astype(float)
        if a==b:
            v = np.full(2, np.exp(-d*a))
        else:
            v = bounded_energy_bounds(a,b,w@y/p,w@(y*y)/p,d)
        bounds[int(event[cells==c][0])] += p*v
    return ratio_interval(*bounds[1], *bounds[0])


def finite(cells,event,ids,ener,cal_id,cal_e,d,upper):
    """Fixed polynomial witnesses. No dependence on held-out data except averages."""
    # Center common exponent at its maximum. Thus the tilt is in [0,1].
    normalize = lambda a: a/upper if d>=0 else 1-a/upper
    t = abs(d)*upper
    y, z = normalize(ener), normalize(cal_e)
    lo,hi = np.zeros(len(z)), np.ones(len(z))
    for c in np.unique(cells):
        u = y[cells[ids]==c]
        if len(u)<2 or u.mean()<=1.e-9 or u.mean()>=1-1.e-9:
            continue
        m, v = u.mean(), (u*u).mean()
        k = cells[cal_id]==c
        for h,end,arr in [((m-v)/(1-m),1,lo),(v/m,0,hi)]:
            h = np.clip(h,0,1)
            if abs(end-h)<1e-6:
                continue
            # Stable remainder coefficient of the exponential.
            a = -t*(end-h)
            coef = (np.expm1(a)-a)/(end-h)**2
            q = np.exp(-t*h)*(1-t*(z[k]-h)+coef*(z[k]-h)**2)
            arr[k] = np.clip(q,0,1)
    act = np.exp(-t*z)
    if np.any(lo>act+1e-8) or np.any(hi<act-1e-8):
        raise AssertionError("Witness direction")
    eps = np.sqrt(np.log(4/.05)/(2*len(z)))
    def estimate(l,h):
        out=[]
        for side in [True,False]:
            k = event[cal_id]==side
            out += [max(0,(l*k).mean()-eps),min(1,(h*k).mean()+eps)]
        return ratio_interval(*out)
    return estimate(lo,hi),estimate(act,act)


def models(x,e,levels):
    models = {}
    for name,h in [('Linear',0),('Spectrum',12)]:
        models[name] = [Spectrum(x,e,levels=levels,seed=s,hidden=h)
                        for s in STARTS]
    models['Query'] = [Query(x,e,s,GRID) for s in STARTS]
    return models


def forecast(x,e,k,d,nk,models,rb=None):
    """Return bin probabilities at a common empirical reference distribution."""
    hist = lambda a: np.bincount(k,a,minlength=nk)
    w, ess = weights(e,d)
    count = np.bincount(k,minlength=nk)
    mu = hist(e)/np.maximum(1,count)
    var = hist((e-mu[k])**2)/np.maximum(1,count)
    ans = {'Direct':hist(w),'Frozen':count/len(k),
           'Energy':hist(softmax(-d*mu[k])),
           'Cumulant':hist(softmax(-d*mu[k]+.5*d*d*var[k]))}
    if rb is not None:
        ans['Bridge'] = hist(weights(rb,d)[0])
    _, ix = np.unique(x,axis=0,return_inverse=True)
    # Structural histogram with exact empirical tilt inside each observed cell.
    ix = ix.ravel()
    fac = np.bincount(ix,w)/np.bincount(ix)
    ans['Histogram'] = hist(fac[ix])
    np.testing.assert_allclose(ans['Histogram'],ans['Direct'], atol=1e-12)
    for name, fitted in models.items():
        trials = np.array([hist(softmax(m.logfactor(x,d))) for m in fitted])
        ans[name] = trials.mean(0)
        if name=='Spectrum':
            ans['Start200'],ans['Start201'] = trials
    return ans, ess/len(k)


def record(output,tag,beta,truth,obs,models,d,side,rb=None):
    x,e,k=obs
    means,ess=forecast(x,e,k,d,len(truth),models,rb)
    for method,p in means.items():
        np.testing.assert_allclose(p.sum(),1.,atol=1.e-12)
        actual,est = truth[side].sum(),p[side].sum()
        output.append(dict(**tag,beta=beta,method=method,truth=actual,
                           pred=est,error=abs(actual-est),tv=.5*abs(truth-p).sum(),
                           ess=ess,cap=sum(m.net.status!=0 for m in models.get(method,[])),
                           decision=int((est>.5)!=(actual>.5))))


def bend(rep,ntrain,coup,output,cert):
    seed=9000+rep
    e,x,g=chain(16,coup)
    ref=softmax(-.6*e)
    event=g[:,0]>=3
    def data(size,seed):
        b=sample_bits(16,.6,coup,size,np.random.default_rng(seed))
        ids=b[:,::2]@(1<<np.arange(8))
        ener=b.sum(1)+coup*np.abs(np.diff(b,axis=1)).sum(1)
        return ids,ener
    ids,ener=data(ntrain,seed)
    cal_id,cal_e=data(8192,seed+30000)
    train=g[ids]
    fits=models(train,ener,np.unique(e))
    tag=dict(system='bend'+str(coup),seed=seed,n=ntrain)
    partitions={'None':event.astype(int),
                'Count':assign(g[:,0],event),
                'Random':assign(np.random.default_rng(seed+80).random(len(g)),event)}
    for name in ('Linear','Spectrum'):
        score=np.mean([m.mass(g)@m.levels for m in fits[name]],axis=0)
        partitions[name]=assign(score,event)
    partitions['Full']=np.arange(len(g))
    for beta in [.5,.7,.2,1.2]:
        d=beta-.6
        truth=recursion(16,beta,coup)
        exact=np.bincount(g[x,0],softmax(-beta*e))
        np.testing.assert_allclose(truth,exact,atol=1.e-12)
        record(output,tag,beta,truth,(train,ener,train[:,0]),fits,d,
               np.arange(9)>=3)
        if coup==0:
            continue
        p=truth[3:].sum()
        def emit(model,kind,limits,groups):
            l,h=limits
            if kind.startswith('Pop') and not l-1.e-10<=p<=h+1.e-10:
                raise AssertionError((model,kind,beta,p,l,h))
            cert.append(dict(**tag,beta=beta,method=model,kind=kind,groups=groups,
                             truth=p,lo=l,hi=h,width=h-l,
                             accepts=int(h-l<=.1),covers=int(l-1e-10<=p<=h+1e-10)))
        for name,bins in partitions.items():
            if name=='Full' and rep>0:
                continue
            groups=len(np.unique(bins))
            for local in [False,True]:
                limits=intervals(bins,event,x,e,ref,d,local)
                emit(name,'PopLocal' if local else 'Pop',limits,groups)
            if name!='Full':
                limits,direct=finite(bins,event,ids,ener,cal_id,cal_e,d,e.max())
                emit(name,'Sample',limits,groups)
                if name=='None':
                    emit('Direct','Sample',direct,0)


def continuous(rep,ntrain,output,checks):
    seed=9000+rep
    edges=np.r_[np.arange(13),np.inf]
    pos,r,e=bridge(16,1.,ntrain,np.random.default_rng(seed+60000))
    k=np.searchsorted(edges,r,side='right')-1
    x=np.column_stack([r,r*r,terminal(r)])
    fits=models(x,e,None)
    tag=dict(system='bridge',seed=seed,n=ntrain)
    for j,beta in enumerate([.9,1.1,.55,1.55]):
        truth=radial(16,beta,edges)
        record(output,tag,beta,truth,(x,e,k),fits,beta-1,np.arange(13)<3,
               r*r/32+terminal(r))
        if ntrain==512:
            target,rt,et=bridge(16,beta,4096,np.random.default_rng(seed+80000+j*100))
            residual=et-terminal(rt)-rt*rt/32
            checks.append(dict(seed=seed,beta=beta,truth=sum(truth[:3]),
                               sampled=np.mean(rt<3),hidden=residual.mean(),
                               expected=22.5/beta))


if __name__=='__main__':
    out,cert,checks=[],[],[]
    for rep in range(int(sys.argv[1]) if len(sys.argv)>1 else 24):
        for n in [512,4096]:
            bend(rep,n,1,out,cert)
            bend(rep,n,0,out,cert)
            continuous(rep,n,out,checks)
        for name,table in [('points',out),('bounds',cert),('independent',checks)]:
            save(name,table)
        print('replicate',rep+1,flush=True)
