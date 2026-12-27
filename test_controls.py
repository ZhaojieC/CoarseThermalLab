"""Independent checks and failure cases, run with python -m unittest -v."""
import unittest
import numpy as np
from scipy.optimize import linprog
from scipy.special import softmax
from numpy.testing import assert_allclose as close
from tilt import Spectrum, weights
from systems import chain, recursion, radial, bridge, terminal
from study import assign
from audit_gate import inverse, channel, truth, phase, anchor, GAP
from lesson import bounded_energy_bounds, event_probability_bounds, certify_prediction


class Controls(unittest.TestCase):
    def test_discrete_moment_lp(self):
        e=np.arange(4.)
        v=np.vander(e,3,increasing=True).T
        z=np.zeros_like(v)
        a=np.block([[v,z],[z,v],[np.eye(4),np.eye(4)]])
        rhs=np.r_[np.tile([.5,.75,1.5],2),[.125,.375,.375,.125]]
        obj=np.r_[2.**(-e),np.zeros(4)]/(27/64)
        for sign,expected in [(1,13/27),(-1,14/27)]:
            opt=linprog(sign*obj,A_eq=a,b_eq=rhs,method='highs',
                        options={'threads':1})
            self.assertTrue(opt.success)
            close(sign*opt.fun,expected)
        self.assertFalse(certify_prediction(.5,[13/27,14/27],.01)[1])

    def test_event_and_scale(self):
        x=np.arange(6.)[:,None]
        y=np.array([0.,1.,1.,0.,2.,2.])
        net=Spectrum(x,y,levels=np.arange(3.))
        moved=Spectrum(x,y+7,levels=np.arange(3.)+7)
        close(net.probability(x,y==0,0),1/3)
        for d in [.2,-.2]:
            close(weights(y,d)[0],weights(y+7,d)[0])
            close(net.probability(x,y==0,d),moved.probability(x,y==0,d))
            close(bounded_energy_bounds(7,10,8.5,73,d),
                  bounded_energy_bounds(0,3,1.5,3,d)*np.exp(-7*d))
        with self.assertRaises(ValueError):
            net.probability(x,[1],.1)
        with self.assertRaises(ValueError):
            Spectrum(x,y,levels=[0,1])
        with self.assertRaises(ValueError):
            weights([np.nan],.1)
        with self.assertRaises(ValueError):
            event_probability_bounds([1.],[.6],[.5],[1])

    def test_refinement_separation(self):
        rng=np.random.default_rng(10)
        event=np.arange(256)%5==0
        for score in [np.ones(256),rng.normal(size=256),np.arange(256)%7]:
            labels=assign(score,event)
            self.assertLessEqual(len(set(labels)),8)
            for v in np.unique(labels):
                self.assertEqual(len(set(event[labels==v])),1)

    def test_small_and_large_bends(self):
        for k in [2,4,16]:
            for j in [0,1]:
                e,x,g=chain(k,j)
                for beta in [.2,.5,.6,.7,1.2]:
                    close(np.bincount(g[x,0],softmax(-beta*e)),recursion(k,beta,j),
                          atol=1e-12)

    def test_coordinates(self):
        z,r,e=bridge(16,1.,2048,np.random.default_rng(145))
        step=np.diff(z,axis=1,prepend=np.zeros((len(z),1,3)))
        close(np.linalg.norm(z[:,-1],axis=1),r,atol=1e-12)
        close(.5*(step**2).sum((1,2))+terminal(r),e)
        self.assertLess(abs((e-anchor(r)).mean()-22.5),.5)
        for beta in [.55,.9,1.,1.55]:
            close(truth(beta,'constant'),radial(16,beta,np.r_[np.arange(13),np.inf]))
        close(truth(1.,'switch'),truth(1.,'constant'))

    def test_pilot_weights(self):
        c=channel()
        close(c.sum(1),[1,1])
        grid=np.arange(1,20)/20
        h=inverse(c,grid)
        close(h@c.T,np.tile([0.,1.],(len(grid),1)),atol=1e-12)
        for idx,t in enumerate(grid):
            mix=(1-t)*c[0]+t*c[1]
            close((h*h)@mix-h[idx]**2@mix,((h-h[idx])**2)@mix,atol=1e-12)
        with self.assertRaises(ValueError):
            inverse(c[[0,0]],grid)
        self.assertGreater(np.max(abs(h@(channel(24.5)-c).T)),.01)


if __name__=='__main__':
    unittest.main()
