"""Exact canonical reference systems, reduced units and k_B=1."""
import numpy as np
from scipy.special import softmax
from scipy.integrate import quad


def states(n):
    return ((np.arange(2**n)[:,None] >> np.arange(n)) & 1).astype(int)


def geometry(bits):
    return np.column_stack([bits.sum(1),np.abs(np.diff(bits,axis=1)).sum(1),
                            bits[:,-1]])


def chain(n=16, coupling=1):
    b = states(n)
    e = b.sum(1)+coupling*np.abs(np.diff(b,axis=1)).sum(1)
    x = b[:,::2] @ (1<<np.arange(n//2))
    return e, x, geometry(states(n//2))


def recursion(n, beta, coupling):
    # Transfer recursion over the last bit and accumulated visible count.
    v = np.zeros((2,n//2+1))
    v[0,0], v[1,1] = 1., np.exp(-beta)
    for j in range(1,n):
        w = np.zeros_like(v)
        for last in range(2):
            for bit in range(2):
                shift = bit if j%2==0 else 0
                w[bit,shift:] += v[last,:len(v[0])-shift]*np.exp(
                    -beta*(bit+coupling*abs(bit-last)))
        v = w
    return v.sum(0)/v.sum()


def sample_bits(n, beta, coupling, size, rng):
    """Independent draws via backward messages and forward simulation."""
    b = np.arange(2)
    t = np.exp(-beta*(b[None,:]+coupling*np.abs(b[:,None]-b[None,:])))
    z = np.ones((n,2))
    for j in reversed(range(n-1)):
        z[j] = t@z[j+1]
        z[j] /= z[j].sum()
    seq = np.empty((size,n),int)
    p = np.exp(-beta*b)*z[0]
    seq[:,0] = rng.random(size)<p[1]/p.sum()
    for j in range(1,n):
        p = t*z[j]
        seq[:,j] = rng.random(size)<(p[:,1]/p.sum(1))[seq[:,j-1]]
    return seq


def terminal(r):
    return -3*np.exp(-r*r/8)


def bridge(n,beta,size,rng):
    # Sample endpoint by rejection and the internal Gaussian bridge exactly.
    accepted = []
    total = 0
    while total<size:
        num = max(200,3*(size-total))
        z = rng.normal(0, np.sqrt(n/beta), (num,3))
        u = terminal(np.linalg.norm(z,axis=1))
        ok = rng.random(num)<np.exp(-beta*(u+3))
        accepted.append(z[ok])
        total += ok.sum()
    end = np.concatenate(accepted)[:size]
    step = rng.normal(0,1/np.sqrt(beta),(size,n,3))
    step += ((end-step.sum(1))/n)[:,None,:]
    r = np.linalg.norm(step.sum(1),axis=1)
    e = .5*(step*step).sum((1,2))+terminal(r)
    return step.cumsum(1), r, e


def radial(n,beta,edges):
    def density(r):
        return r**2*np.exp(-beta*(r*r/(2*n)+terminal(r)))
    v = np.array([quad(density,a,b,epsabs=1e-11,epsrel=1e-11)[0]
                  for a,b in zip(edges,edges[1:])])
    return v/v.sum()
