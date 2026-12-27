"""Python 3 standard library only. No data files, training or random sampling."""
from math import exp, fsum, isclose, pi, ceil
import argparse

def V(u):
    return u*u/2 + u**4/4

def box(t,L,n):
    # Midpoint rule for the full two-stretch square, factorized by symmetry.
    h=L/n
    one=2*h*fsum(exp(-t*V((i+0.5)*h)) for i in range(n))
    return one*one

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--beta',type=float,default=.5,choices=[.49,.5,.51])
    beta=parser.parse_args().beta
    t=2*beta-1
    # Gaussian envelope for the omitted tails at reference beta0=1.
    # Rectangle sums for a decreasing integrand bracket the finite integral.
    L=8
    n=100000
    h=L/n
    lo=2*h*fsum(exp(-V(i*h)) for i in range(1,n+1))
    hi=lo+2*h+2*exp(-L*L/2)/L
    z=box(1,L,n)
    assert lo**2 < z < hi**2 < 2*pi
    print(f'beta={beta}  t={t:.4f}  reference Z ~ {z:.9f}')
    print('L    truncated E[W^2]    rectangle bounds (t=0 only)')
    prev=0
    for width in (1,2,4,8,16):
        # Resolve the steep outer edge on the growing side.
        m=max(8192,ceil(128*max(0,-t)*(width**2+width**4)))
        val=box(t,width,2*m)/z
        assert isclose(val,box(t,width,m)/z,rel_tol=1e-5)
        assert val>=prev-1e-11
        prev=val
        extra=''
        if t==0:
            assert isclose(val,4*width**2/z)
            assert 4*width**2/hi**2 < val < 4*width**2/lo**2
            extra=f'{4*width**2/hi**2:.6f} .. {4*width**2/lo**2:.6f}'
        print(f'{width:2d}   {val:17.8g}    {extra}'.rstrip())
    # Illustrative configurations only. The threshold is the published 1.25.
    pairs=[(0,0),(.5,.5),(1,0),(1,1)]
    w=[exp((1-beta)*(V(u)+V(v))) for u,v in pairs]
    fraction=fsum(w)**2/(len(w)*fsum(a*a for a in w))
    event=fsum(a for a,(u,v) in zip(w,pairs) if abs(u+v)>1.25)/fsum(w)
    assert 0<=event<=1 and .9<fraction<=1
    print(f'four chosen frames, ESS/n={fraction:.6f}, event ratio={event:.6f}')

if __name__=='__main__':
    main()
