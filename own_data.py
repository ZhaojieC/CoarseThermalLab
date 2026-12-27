"""Score a reference equilibrium CSV with named features and a binary event."""
import argparse
import numpy as np
from tilt import Spectrum, weights


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('file')
    p.add_argument('--beta0',type=float,required=True)
    p.add_argument('--beta',type=float,required=True)
    args=p.parse_args()
    if not (np.isfinite([args.beta0,args.beta]).all() and min(args.beta0,args.beta)>0):
        p.error('Use positive finite inverse temperatures')
    a=np.atleast_1d(np.genfromtxt(args.file,delimiter=',',names=True,dtype=float))
    columns=[s for s in a.dtype.names if s.startswith('x_')]
    if not columns or not {'energy','event'}.issubset(a.dtype.names):
        p.error('Supply energy, event and at least one x_ column')
    x=np.column_stack([a[c] for c in columns])
    event=a['event']
    delta=args.beta-args.beta0
    if not np.isin(event,[0,1]).all():
        p.error('event must be binary')
    w,ess=weights(a['energy'],delta)
    net=Spectrum(x,a["energy"],maxiter=600)
    print('samples',len(x),'direct',float(w@event),'effective count',ess)
    print('spectral estimate',net.probability(x,event,delta),
          'optimizer status',net.net.status)
    print('Exploratory estimates only. No physical tail bound supplied.')


if __name__=='__main__':
    main()
