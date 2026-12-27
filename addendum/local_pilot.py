"""One additional paired comparison. No released estimator is trained."""
import csv
import math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from scipy.special import gammaincc, softmax
from scipy.stats import t as student
import audit_gate as ag


def local(r, y, query, f):
    """Smooth a signed inverse response in one dimension, then clip."""
    r,y,x=map(np.asarray,(r,y,query))
    if (r.ndim!=1 or x.ndim!=1 or not len(r) or r.shape!=y.shape
            or not np.isfinite(r).all() or not np.isfinite(x).all()
            or y.dtype.kind not in 'iu' or np.any((y<0)|(y>=f.shape[1]))):
        raise ValueError('Expected finite radii and valid channel indices')
    h=ag.inverse(f,np.array([.5]))[0,y]
    k=math.ceil(len(r)**.6)
    order=np.argsort(r,kind='stable')
    a=r[order]
    # Consecutive k-windows exchange one endpoint at their midpoint.
    if np.any(np.diff(a)==0):
        return np.clip([h[np.lexsort((r,abs(r-q)))[:k]].mean() for q in x],0,1)
    left=np.searchsorted((a[k:]+a[:-k])/2,x,side='left')
    sums=np.r_[0.,np.cumsum(h[order])]
    return np.clip((sums[left+k]-sums[left])/k,0,1)


def target(beta, shift):
    """Evaluation only. Change the contact overflow energies and phase volumes."""
    d=beta-1
    factor=np.exp(-d*ag.GAP)
    q=gammaincc(22.5,beta*(42-ag.GAP*np.arange(2)))
    def density(r, inside):
        p=ag.phase(r,'switch')
        part=1-p+p*factor
        if inside:
            part+=np.expm1(-shift*d)*((1-p)*q[0]+p*factor*q[1])
        return r*r*np.exp(-beta*ag.anchor(r))*part
    a=quad(density,0,3,args=(True,),epsabs=1e-11,epsrel=1e-12)[0]
    b=quad(density,3,np.inf,args=(False,),epsabs=1e-11,epsrel=1e-12)[0]
    return a/(a+b)


def released(name):
    with open(Path(ag.__file__).parent/'results'/(name+'.csv'),newline='') as fh:
        return {(int(a['seed']),float(a['beta']),a['method']):a
                for a in csv.DictReader(fh) if a['n']=='4096' and a['law']=='switch'}


def physical_interval(lo,hi,bounds=None):
    """External positive bounds on the true/nominal tilt up to common scale.
    Use (1,1) only with physical justification. Default to abstention.
    """
    if not 0<=lo<=hi<=1:
        raise ValueError("Invalid probability interval")
    if bounds is None:
        return 0.,1.
    m,M=bounds
    if not 0<m<=M or not math.isfinite(M):
        raise ValueError("Expected finite ordered positive bounds")
    if m==M:
        return lo,hi
    ratio=m/M
    low=1. if lo==1 else ratio*lo/(ratio*lo+(1-lo))
    high=0. if hi==0 else hi/(hi+ratio*(1-hi))
    return low,high


def decisions(point,lo,hi,base,alt):
    ok=int(max(abs(lo-point),abs(hi-point))<=.05)
    return ok,ok*int(abs(point-alt)>.05),ok*int(max(abs(point-alt),abs(point-base))<=.05)


def write(name,rows):
    with Path(__file__).with_name(name+'.csv').open('w',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def run():
    gates,checks=released('gates'),released('calibration')
    f=ag.channel()
    betas=sorted(ag.BETAS)
    refs={b:(target(b,0),target(b,120),ag.tail(b)) for b in betas}
    rows=[]
    for seed in range(12000,12024):
        r,e=ag.sim(seed,4096,'switch')
        x,u=ag.sim(seed+20000,8192,'switch')
        y,j=ag.observation(r,e),ag.observation(x,u)
        pilot=local(r,y,np.r_[r,x],f)
        fit,t=pilot[:len(r)],pilot[len(r):]
        h=ag.inverse(f,t)[np.arange(len(x)),j]
        half=ag.inverse(f,np.array([.5]))[0,j]
        for b in betas:
            base,alt,tail=refs[b]
            d=b-1
            neural=gates[seed,b,'Tanh']
            npoint=float(neural['pred'])
            direct=float(gates[seed,b,'Direct']['pred'])
            q=checks[seed,b,'Tanh']
            const=checks[seed,b,'Half']
            np.testing.assert_allclose(
                [base,softmax(-d*e)[r<3].sum(),half.var(ddof=1),tail],
                [float(neural['truth']),direct,float(const['scorevar']),float(q['tail'])],
                rtol=0,atol=1e-11)
            w=np.exp(-d*ag.anchor(r))*(1+np.expm1(-d*ag.GAP)*fit)
            point=w[r<3].sum()/w.sum()
            lo,hi=ag.interval(x,j,t,b,f,tail)
            row=dict(seed=seed,beta=b,truth=base,alternative=alt,local=point,
                     tanh=npoint,cubic=float(gates[seed,b,'Cubic']['pred']),
                     direct=direct,cap=int(neural['cap']),local_var=h.var(ddof=1),
                     tanh_var=float(q['scorevar']),half_var=half.var(ddof=1))
            for name in ('local','tanh','cubic','direct'):
                row[name+'_err']=abs(row[name]-base)
            for name,ab in [('local',(lo,hi)),('tanh',(float(q['lo']),float(q['hi']))),
                            ('half',(float(const['lo']),float(const['hi'])))]:
                row[name+'_lo'],row[name+'_hi']=ab
                row[name+'_width']=ab[1]-ab[0]
                for key,v in zip(('support','false','both'),decisions(npoint,*ab,base,alt)):
                    row[name+'_'+key]=v
            for key,v in zip(('support','false','both'),decisions(point,lo,hi,base,alt)):
                row['own_'+key]=v
            if not np.all(np.isfinite(list(row.values()))):
                raise ArithmeticError('Nonfinite result')
            rows.append(row)
    write('matched',rows)
    summary=[]
    for b in betas:
        g=[r for r in rows if r['beta']==b]
        a={k:np.array([r[k] for r in g]) for k in g[0]}
        row={k:(v.sum() if k=='cap' or k.endswith(('_support','_false','_both')) else v.mean())
             for k,v in a.items() if k!='seed'}
        for metric in ['var','err','width']:
            z=a['local_'+metric]-a['tanh_'+metric]
            h=student.ppf(.975,23)*z.std(ddof=1)/np.sqrt(len(z))
            row.update({metric+'_diff':z.mean(),metric+'_lower':z.mean()-h,
                        metric+'_upper':z.mean()+h,metric+'_wins':int((z<0).sum())})
        summary.append(row)
    write('summary',summary)


if __name__=='__main__':
    run()
