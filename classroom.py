"""Run with python classroom.py. Only NumPy is needed."""
import numpy as np
from lesson import (bounded_energy_bounds, event_probability_bounds,
                    certify_prediction, run_all_tests)


def classroom():
    # Eliminate hidden q: H(x,q)=U(x)+k(x)q^2/2
    # Integrating a Gaussian gives Z_x=exp(-beta U) sqrt(2 pi/(beta k)).
    rng = np.random.default_rng(77)
    for k in (1., 4.):
        q = rng.normal(size=100000) / np.sqrt(k)
        print('spring', k, 'mean hidden energy', np.mean(k*q*q/2),
              'exact', .5, 'relative statistical weight', k**-.5)
    d = np.log(2.)
    E = np.arange(4.)
    laws = np.array([[.25, 0, .75, 0], [0, .75, 0, .25]])
    exact = laws @ np.exp(-d*E)
    first = np.exp(-d*(laws@E))
    second = first*np.exp(.5*d*d*(laws@(E*E)-(laws@E)**2))
    for name, w in [('energy', first), ('two cumulants', second),
                    ('full histogram', exact)]:
        print(name, 'P(A)', w[0]/sum(w))
    lo, hi = bounded_energy_bounds(0, 3, 1.5, 3, d)
    bounds = event_probability_bounds([.5]*2, [lo]*2, [hi]*2, [1, 0])
    print('event bounds', bounds, 'risk and acceptance at 0.01',
          certify_prediction(.5, bounds, .01))
    def audit(e):
        return bounded_energy_bounds(0, 3, e.mean(), (e**2).mean(), d)
    parent = audit(E)
    child = (audit(E[:2])+audit(E[2:]))/2
    print('parent and child', parent, child,
          'relative reduction', float(1-np.ptp(child)/np.ptp(parent)))
    print('Exercise: swap the two rows and repeat. Which predictions move?')


if __name__ == '__main__':
    run_all_tests()
    classroom()
