import unittest
import numpy as np
from addendum.local_pilot import local, target, decisions, physical_interval
import audit_gate as ag


class SmallChecks(unittest.TestCase):
    def test_window(self):
        f=np.array([[.8,.2],[.2,.8]])
        y=np.array([1,0,0,1,0,1])
        x=np.array([-1.,1.5,2.5,3.,7.])
        for r in (np.array([0,3,1,5,2,4]),np.array([0,3,1,5,2,2])):
            # n=6 gives k=3. Solve the two moment equations directly.
            h=np.linalg.solve(f,[0.,1.])
            expected=[]
            for z in x:
                indices=sorted(range(6),key=lambda i:(abs(r[i]-z),r[i],i))
                expected.append(np.clip(h[y[indices[:3]]].mean(),0,1))
            np.testing.assert_allclose(local(r,y,x,f),expected,atol=1e-13)

    def test_unidentified(self):
        with self.assertRaises(ValueError):
            local([0],[1],[0],np.ones((2,2))/2)

    def test_overflow(self):
        r=np.array([2.,2.,4.])
        e=ag.anchor(r)+np.array([43.,39.,45.])
        np.testing.assert_array_equal(ag.observation(r,e),ag.observation(r,e+[120,0,0]))
        self.assertAlmostEqual(target(1,0),target(1,120),places=13)
        self.assertGreater(target(.9,120),target(.9,0))
        self.assertEqual(decisions(.3,.28,.32,.31,.9),(1,1,0))

    def test_distortion(self):
        self.assertEqual(physical_interval(.28,.32),(0.,1.))
        self.assertEqual(physical_interval(.28,.32,(1,1)),(.28,.32))
        np.testing.assert_allclose(physical_interval(.2,.6,(1,2)),[1/9,.75])
        with self.assertRaises(ValueError):
            physical_interval(.2,.6,(0,1))
        self.assertEqual(decisions(.3,*physical_interval(.28,.32),.31,.9),(0,0,0))

    def test_refusal(self):
        self.assertEqual(decisions(.5,.43,.51,.5,.9),(0,0,0))


if __name__=='__main__':
    unittest.main()
