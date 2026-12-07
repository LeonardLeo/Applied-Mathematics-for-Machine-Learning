import unittest
import numpy as np
from sklearn.linear_model import LinearRegression,Ridge
from statistical_learning import least_squares,gaussian_map,design,PooledGaussian
class Tests(unittest.TestCase):
    def test_linear_reference(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,5));y=rng.normal(size=100)
        np.testing.assert_allclose(design(x)@least_squares(x,y),LinearRegression().fit(x,y).predict(x),atol=1e-10)
    def test_map_reference(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(100,5));y=rng.normal(size=100)
        np.testing.assert_allclose(design(x)@gaussian_map(x,y,3),Ridge(alpha=3).fit(x,y).predict(x),atol=1e-10)
    def test_singular_covariance(self):
        x=np.array([[0,0],[1,1],[10,10],[11,11]],dtype=float);y=np.array([0,0,1,1])
        m=PooledGaussian(.1).fit(x,y);np.testing.assert_array_equal(m.predict(x),y)
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):gaussian_map([[1],[2]],[1,2],-1)
        with self.assertRaises(ValueError):least_squares([[float("nan")]],[0])
if __name__=="__main__":unittest.main()
