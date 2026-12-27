"""Exploratory latent excitation and independent calibration. Reduced units."""
import numpy as np
from scipy.special import gammainc, expit, softmax
from scipy.integrate import quad
from scipy.optimize import minimize
from systems import bridge, terminal
from study import save, STARTS

GAP = 6.
EDGES = np.r_[np.arange(13.),np.inf]
CUTS = np.r_[0., np.arange(10.,43.,2), np.inf]
BETAS = [.9,1.1,.55,1.55]


def phase(r, law):
    if law=='constant':
        return .3+0*r
    return .04+.92*np.exp(-((r-3.8)/1.45)**2)


def anchor(r):
    return r*r/32+terminal(r)


def sim(seed,n,law):
    rng=np.random.default_rng(seed)
    _,r,e=bridge(16,1.,n,rng)
    return r,e+GAP*(rng.random(n)<phase(r,law))


def channel(shape=22.5):
    return np.stack([np.diff(gammainc(shape,np.maximum(0,CUTS-b)))
                     for b in (0.,GAP)])


def observation(r,e):
    return np.searchsorted(CUTS[1:-1],e-anchor(r),side='right')


def likelihood(y,f,chan):
    return (1-f)*chan[0,y]+f*chan[1,y]


def gate(r,y,rnew,chan,method,seed=200,maxiter=160):
    """Fit by marginal categorical likelihood without excitation labels."""
    if method=='Binned':
        idx=np.minimum(r.astype(int),12)
        pred=np.empty(13)
        for k in range(13):
            z=y[idx==k]
            if not len(z):
                z=y
            lo,hi=0.,1.
            for _ in range(40):
                t=(lo+hi)/2
                score=((chan[1,z]-chan[0,z])/likelihood(z,t,chan)).sum()
                if score>0:
                    lo=t
                else:
                    hi=t
            pred[k]=(lo+hi)/2
        return pred[np.minimum(rnew.astype(int),12)],0
    def basis(z):
        u=(z-4)/2
        v=[np.ones_like(z),u]
        if method=='Cubic':
            # Compact C2 cubic B-splines, spacing 1.5
            for k in np.arange(0,13,1.5):
                a=np.abs(z-k)/1.5
                v.append((np.maximum(2-a,0)**3-4*np.maximum(1-a,0)**3)/6)
        return np.stack(v,axis=1)
    x=basis(r)
    p=x.shape[1]
    net=method=='Tanh'
    h=8
    theta=np.random.default_rng(seed).normal(0,.55,h*(p+1)+1) if net else np.zeros(p)

    def predict(z,x):
        if net:
            a=np.tanh(x@z[:p*h].reshape(p,h))
            return expit(a@z[p*h:-1]+z[-1]),a
        return expit(x@z),None

    def objective(z):
        t,a=predict(z,x)
        mass=likelihood(y,t,chan)
        grad=-(chan[1,y]-chan[0,y])*t*(1-t)/(mass*len(y))
        if net:
            jac=np.r_[(x.T@((grad[:,None]*z[p*h:-1])*(1-a*a))).ravel(),
                       a.T@grad,grad.sum()]
        else:
            jac=x.T@grad
        reg=1.e-4
        return -np.log(mass).mean()+.5*reg*(z@z),jac+reg*z

    fit=minimize(objective,theta,jac=True,method='L-BFGS-B',
                 options=dict(maxiter=maxiter,ftol=1.e-10,gtol=1.e-6))
    if not np.isfinite(fit.fun):
        raise ArithmeticError('Gate failed')
    return predict(fit.x,basis(rnew))[0],int(fit.status)


def inverse(channel,t):
    """Minimum pilot-variance unbiased response over a known two-row channel."""
    t=np.clip(np.asarray(t)[:,None],.05,.95)
    diff=channel[1]-channel[0]
    density=channel[0]+t*diff
    q=np.divide(diff,density,out=np.zeros_like(density),where=density>0)
    info=q@diff
    if np.any(info<1e-12):
        raise ValueError('The energy channel cannot identify the excitation')
    return t+q/info[:,None]


def truth(beta,law):
    def density(r):
        return (r*r*np.exp(-beta*anchor(r))*
                (1+phase(r,law)*np.expm1((1-beta)*GAP)))
    p=np.array([quad(density,a,b,epsabs=1e-11)[0]
                for a,b in zip(EDGES,EDGES[1:])])
    return p/p.sum()


def tail(beta):
    # Uniform truncation at r=12, known marginal at beta0 and 0<=p<=1.
    f=lambda r:r*r*np.exp(-anchor(r))
    z=quad(f,0,np.inf)[0]
    d=beta-1
    return max(1,np.exp(-d*GAP))*quad(lambda r:r*r*np.exp(-beta*anchor(r)),
                                        12,np.inf)[0]/z


def interval(r, y, t, beta, chan, remainder):
    # Piecewise constant pilot to make the range calculation exact.
    pilots=np.arange(1,20)/20
    h=inverse(chan,pilots)
    a=np.argmin(abs(t[:,None]-pilots),axis=1)
    d=beta-1
    weights=np.exp(-d*anchor(r))
    factor=np.expm1(-d*GAP)
    z=weights*(1+factor*h[a,y])
    def pair(mask,left,right):
        sample=z*mask
        scale=max(np.exp(-d*anchor(left)),np.exp(-d*anchor(right)))
        v=1+factor*h
        width=scale*(max(0,v.max())-min(0,v.min()))
        # One-sided empirical Bernstein bound with four claims per query.
        L=np.log(8/.05)
        radius=(np.sqrt(2*sample.var(ddof=1)*L/len(r))
                +7*width*L/(3*(len(r)-1)))
        return max(0,sample.mean()-radius),max(0,sample.mean()+radius)
    l,u=pair(r<3,0,3)
    b,c=pair((r>=3)&(r<12),3,12)
    c+=remainder
    return l/(l+c) if l+c else 0.,u/(u+b) if u+b else 1.


def main():
    out,checks=[],[]
    chan=channel()
    tails={b:tail(b) for b in BETAS}
    for law in ['switch','constant']:
        truths={b:truth(b,law) for b in BETAS}
        for seed in range(12000,12024):
            rc,ec=sim(seed+20000,8192,law)
            yc=observation(rc,ec)
            for n in [512,4096]:
                r,e=sim(seed,n,law)
                y=observation(r,e)
                k=np.minimum(r.astype(int),12)
                x=np.r_[r,rc]
                pilots={'Oracle':phase(x,law),'NoSwitch':np.zeros_like(x)}
                status={}
                for meth in ['Linear','Cubic','Binned','Tanh','WrongBath']:
                    sub='Tanh' if meth=='WrongBath' else meth
                    ch=channel(24.5) if meth=='WrongBath' else chan
                    fits=[gate(r,y,x,ch,sub,s) for s in (STARTS if sub=='Tanh' else [200])]
                    pilots[meth]=np.mean([a for a,_ in fits],axis=0)
                    status[meth]=sum(s!=0 for _,s in fits)
                for beta in BETAS:
                    d=beta-1
                    target=truths[beta]
                    pt=sum(target[:3])
                    for method in list(pilots)+['Direct','Mean']:
                        if method=='Direct':
                            w=softmax(-d*e)
                        else:
                            t=pilots['Tanh' if method=='Mean' else method][:n]
                            w=np.exp(-d*anchor(r))
                            w*=np.exp(-d*GAP*t) if method=='Mean' else (
                                1+np.expm1(-d*GAP)*t)
                            w/=w.sum()
                        bins=np.bincount(k,w,minlength=13)
                        est=sum(bins[:3])
                        out.append(dict(law=law,seed=seed,n=n,beta=beta,
                                        method=method,truth=pt,pred=est,error=abs(est-pt),
                                        tv=.5*abs(target-bins).sum(),ess=1/(n*(w@w)),
                                        decision=int((pt>.5)!=(est>.5)),
                                        cap=status.get(method,0)))
                    for method in ['Tanh','Half','WrongBath']:
                        t=pilots[method][n:] if method!='Half' else np.full_like(rc,.5)
                        ch=chan if method!='WrongBath' else channel(24.5)
                        lo,hi=interval(rc,yc,t,beta,ch,tails[beta])
                        h=inverse(ch,t)
                        obs=h[np.arange(len(rc)),yc]
                        # Signed audit statistic; no clipping in the moment estimate.
                        val=np.exp(-d*anchor(rc))*(1+np.expm1(-d*GAP)*obs)
                        checks.append(dict(law=law,seed=seed,n=n,beta=beta,method=method,
                                           truth=pt,lo=lo,hi=hi,width=hi-lo,tail=tails[beta],
                                           accepts=int(hi-lo<=.1),covers=int(lo<=pt<=hi),
                                           scorevar=obs.var(ddof=1),
                                           signed=val[rc<3].sum()/val.sum()))
    save('gates',out)
    save('calibration',checks)


if __name__=='__main__':
    main()
