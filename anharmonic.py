"""Standalone supplementary experiment. Execute from this folder on CPU."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

from pathlib import Path
import csv
import numpy as np
from scipy.integrate import quad
from scipy.special import erfc, roots_legendre
from scipy.stats import t
from tilt import Spectrum, weights

BETAS=(1.,.5,.9,1.1,2.)
STEPS=(.025,.0125)
REPS=24
CUT=1.25
OUT=Path('results')
OUT.mkdir(exist_ok=True)


def write(name, rows):
    with (OUT/('trimer_'+name+'.csv')).open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def spring(u):
    return .5*u*u+.25*u**4


def force(q):
    a,b=q[0],q[1]-q[0]
    f=b*(1+b*b)
    return np.stack([f-a*(1+a*a),-f])


def trajectories(dt, index, size=4096, burn=200.):
    """Columns are independent paths, rows of each path are correlated."""
    shape=(len(BETAS),REPS)
    # Vectorize replicas, while allocating an independent RNG to each path.
    streams=[np.random.default_rng([417,index,j,i])
             for j in range(len(BETAS)) for i in range(REPS)]
    stride=round(.25/dt)
    start=round(burn/dt)
    steps=start+stride*size
    out=np.empty((size,4,len(streams)))
    q=np.zeros((2,len(streams)))
    v=q.copy()
    f=force(q)
    c=np.exp(-dt)
    sd=np.sqrt(-np.expm1(-2*dt)/np.repeat(BETAS,REPS))
    for base in range(0,steps,512):
        noise=np.stack([s.normal(size=(min(512,steps-base),2)) for s in streams],axis=2)
        for step,xi in enumerate(noise,base+1):
            v+=.5*dt*f
            q+=.5*dt*v
            v=c*v+sd*xi
            q+=.5*dt*v
            f=force(q)
            v+=.5*dt*f
            if step>start and (step-start)%stride==0:
                a,b=q[0],q[1]-q[0]
                out[(step-start)//stride-1]=np.stack([
                    abs(q[1]),spring(a)+spring(b),.5*(v*v).sum(0),-.5*(q*f).sum(0)])
    if not np.isfinite(out).all():
        raise FloatingPointError("nonfinite integration")
    return out.reshape(size,4,*shape).transpose(2,3,1,0)


def quadrature(beta):
    """Two independent integration coordinates for the equilibrium law."""
    def integrate(f,a,b):
        return quad(f,a,b,epsabs=2e-11,epsrel=2e-11)[0]
    w=lambda v: np.exp(-beta*spring(v))
    z=2*integrate(w,0,np.inf)
    r2=4*integrate(lambda v:v*v*w(v),0,np.inf)/z
    # In center coordinates E_min(r) + (1+3r^2/4)y^2 + y^4/2.
    def excess(y,r):
        return (1+.75*r*r)*y*y+.5*y**4
    def inside(r,k=0):
        return 2*integrate(lambda y:excess(y,r)**k*np.exp(-beta*excess(y,r)),0,np.inf)
    def rad(r):
        return 2*np.exp(-2*beta*spring(.5*r))*inside(r)/z**2
    event=integrate(rad,CUT,np.inf)
    normalization=integrate(rad,0,np.inf)
    r2check=integrate(lambda r:r*r*rad(r),0,np.inf)
    # Fixed Gauss-Legendre product rule on u in [-6,6], v in [CUT-u, 9].
    node,ww=roots_legendre(180)
    u=6*node
    low=CUT-u
    half=(9-low)*.5
    v=low[:,None]+half[:,None]*(1+node)
    alternate=2*((6*ww*w(u)*half)@(w(v)@ww))/z**2
    np.testing.assert_allclose([alternate,normalization,r2check],[event,1,r2],
                               atol=2e-10,rtol=0)
    return dict(beta=beta,event=event,second=r2,quadrature_gap=alternate-event,
                check_mass=normalization,check_second=r2check,
                excess0=inside(0,1)/inside(0),excess2=inside(2,1)/inside(2),
                harmonic_event=erfc(CUT*np.sqrt(beta)/2))


def ac_time(a):
    """Heuristic paired positive sum of biased autocorrelations, in saved frames."""
    z=a-np.mean(a)
    cov=np.fft.irfft(abs(np.fft.rfft(z,2*len(a)))**2)[:513]
    if cov[0]<=0:
        return np.nan,np.nan
    rho=cov/cov[0]
    pair=rho[1:].reshape(-1,2).sum(axis=1)
    k=np.flatnonzero(pair<=0)
    return 1+2*pair[:k[0] if len(k) else len(pair)].sum(),rho[1]


def diagnostics(a):
    r,e,kin,vir=a
    y=(r>CUT).astype(float)
    tau,lag=ac_time(y)
    return dict(event=y.mean(),second=np.mean(r*r),kinetic=kin.mean(),
                virial=vir.mean(),lag1=lag,tau=tau,n_corr=len(y)/tau,
                tau2=ac_time(r*r)[0],tauE=ac_time(e)[0],
                half_diff=y[:len(y)//2].mean()-y[len(y)//2:].mean())


def spline(r):
    a=abs(r[:,None]-np.arange(0,4.1,.5))/.5
    return (np.maximum(2-a,0)**3-4*np.maximum(1-a,0)**3)/6


def origin(e):
    return np.round(e-e.min(),7)


def predict(r,e):
    """Only the visible pair enters. No simulator quantities or target samples."""
    en=origin(e)
    z=spline(r)
    x=z-z.mean(axis=0)
    mean=en.mean()+x@np.linalg.solve(x.T@x+.001*len(r)*np.eye(x.shape[1]),
                                    x.T@(en-en.mean()))
    bins=np.linspace(en.min(),en.max(),40)
    quant=bins[np.searchsorted(.5*(bins[1:]+bins[:-1]),en)]
    nets={}
    for name,a,h in [('Tanh',r[:,None],12),('Cubic',z,0)]:
        models=[Spectrum(a,en,levels=bins,seed=s,hidden=h,maxiter=300) for s in (200,201)]
        nets[name]=([m.mass(a) for m in models],[m.net.status for m in models])
    for b in BETAS[1:]:
        d=b-1
        choices={'Frozen':np.ones(len(r))/len(r),'Direct':weights(en,d)[0],
                 'Grid':weights(quant,d)[0],'Mean':weights(mean,d)[0]}
        for name,(laws,status) in nets.items():
            w=np.stack([p@np.exp(-d*bins) for p in laws])
            choices[name]=(w/w.sum(1)[:,None]).mean(0)
        for name,w in choices.items():
            status=nets[name][1] if name in nets else [-1,-1]
            np.testing.assert_allclose(w.sum(),1.,atol=1e-12)
            yield dict(beta=b,method=name,event=w@(r>CUT),second=w@(r*r),
                       weight_fraction=1/(len(w)*(w@w)),status200=status[0],
                       status201=status[1],certificate='abstain')


def controls():
    # Independently differentiate both springs before integrating.
    q=np.array([[.4,-.3],[1.1,1.3]])
    def u(a):
        return spring(a[0])+spring(a[1]-a[0])
    for i in range(2):
        step=np.eye(2)[i,:,None]*1e-6
        np.testing.assert_allclose((u(q-step)-u(q+step))/2e-6,force(q)[i],atol=1e-8)
    # Exact binary fractions test the complete estimator interface under shifts.
    r=np.arange(32)/8
    e=np.arange(32)**2/256
    a=list(predict(r,e))
    for c in [-16.,7.5]:
        b=list(predict(r,e+c))
        for s,v in zip(a,b):
            assert s==v
    # Independent check of the harmonic limit and Boltzmann normalization.
    for b in BETAS:
        num=quad(lambda x:np.exp(-b*x*x/4),CUT,np.inf)[0]*np.sqrt(b/np.pi)
        np.testing.assert_allclose(num,erfc(CUT*np.sqrt(b)/2),atol=1e-11)
    print('Force, harmonic and joint shift controls passed',flush=True)


def summary():
    import pandas as pd
    def load(name):
        return pd.read_csv(OUT/('trimer_'+name+'.csv'))
    v=load('dynamics')
    p=load('predictions')
    if not (len(v)==240 and len(p)==576 and (p.certificate=='abstain').all()):
        raise AssertionError("Missing paths or invalid certificate")
    cols=['event','second','kinetic','virial','lag1','tau','tau2','tauE','n_corr','half_diff']
    a=v.groupby(['dt','beta'])[cols].agg(['mean','sem'])
    a.columns=['_'.join(i) for i in a.columns]
    a.to_csv(OUT/'trimer_diagnostics.csv')
    scores=[]
    for (beta,method),g in p.groupby(['beta','method']):
        direct=p[(p.beta==beta)&(p.method=='Direct')].set_index('rep')
        row=dict(beta=beta,method=method,n=len(g),ess=g.weight_fraction.mean(),
                 status=int((g[['status200','status201']]>0).sum().sum()))
        assert len(g)==len(g.rep.unique())==REPS
        for col in ['event','second']:
            err=col+'_ae'
            diff=g.set_index('rep')[err]-direct[err]
            half=t.ppf(.975,REPS-1)*diff.sem()
            row.update({col+'_mae':g[err].mean(),col+'_se':g[err].sem(),
                        col+'_diff':diff.mean(),col+'_lo':diff.mean()-half,
                        col+'_hi':diff.mean()+half,col+'_wins':int((diff<0).sum()),
                        col+'_target_mae':g[col+'_target_ae'].mean()})
        scores.append(row)
    write('scores',scores)


def run():
    controls()
    # Generate reference trajectories, fit and freeze predictions before scoring.
    samples=[]
    for i,h in enumerate(STEPS):
        samples.append(trajectories(h,i))
    diag=[]
    for h,paths in zip(STEPS,samples):
        for beta,group in zip(BETAS,paths):
            for k,a in enumerate(group):
                diag.append(dict(dt=h,beta=beta,rep=k,**diagnostics(a)))
    write('dynamics',diag)
    preds=[]
    checks=[]
    for rep,(r,e,_,_) in enumerate(samples[0][0]):
        for shift in [-16.,7.5]:
            checks.append(dict(rep=rep,shift=shift,
                               max_abs=np.max(abs(origin(e)-origin(e+shift)))))
        if any(row['max_abs']!=0. for row in checks):
            raise AssertionError('Gauge preprocessing failed')
        preds.extend(dict(rep=rep,**v) for v in predict(r,e))
        print('Reference fit',rep+1,flush=True)
    write('shifts',checks)
    write('frozen',preds)
    exact={b:quadrature(b) for b in BETAS}
    write('truth',list(exact.values()))
    for row in preds:
        b=row['beta']
        val=diagnostics(samples[0][BETAS.index(b)][row['rep']])
        for col in ['event','second']:
            row[col+'_ae']=abs(row[col]-exact[b][col])
            row[col+'_target_ae']=abs(row[col]-val[col])
    write('predictions',preds)
    summary()


if __name__=='__main__':
    run()
